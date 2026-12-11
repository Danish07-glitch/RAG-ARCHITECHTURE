# Chapter 13 — Capstone & Career Launch

> **The final chapter** (after Level 12) · Estimated time: 12–16 hours for the chapter and your job
> materials, plus about 55–70 hours for the capstone build if you reuse your P1–P7 code (the
> [roadmap](00_Course_Roadmap.md) starts it in week 21 and completes it in a five-week extension) ·
> Prerequisites: Chapters 1–12, and at least two of the projects P1–P7 finished
> **What you will build:**
> - a capstone plan for an enterprise AI assistant, in one of three variants, with milestones and a rubric
>   you can score yourself against;
> - a portfolio audit that checks a repository for what a reviewer looks at first, run on three
>   repositories from this course;
> - an evaluation report generator that turns two evaluation runs into the per-slice results table a
>   README links to;
> - a resume-bullet checker, run on bullets written from this course's own measured results and on
>   common weak drafts;
> - a project dossier and a follow-up ladder for the project deep-dive interview;
> - a routine for staying current that changes decisions, not just reading lists.

---

## Chapter at a Glance

The first twelve chapters taught you to build, measure and ship LLM systems. This chapter turns that
work into two things other people can judge: **a capstone project** that shows you can put the parts
together, and **career materials** (a portfolio, a resume, interview answers) that show it quickly and
honestly.

Those are different skills. A strong system can sit in a repository nobody understands in five minutes;
a polished resume can claim results nobody can check. Both fail for the same reason: the reader cannot
verify what they are told. The theme of this chapter is the one you already know from Chapter 12:
**a claim is only as good as the evidence that comes with it**. A README result needs an error bar, a
resume bullet needs a baseline and a method, and an interview answer needs the numbers and the
trade-offs behind it.

The chapter has two halves:

- **The capstone (§13.1–13.2).** The brief of project P8, an enterprise AI assistant with authentication,
  authorization, monitoring, evaluation and deployment; three variants so that portfolios differ;
  milestones that keep a working system at every step; and a rubric with observable levels.
- **The career launch (§13.3–13.6).** Engineering the portfolio so a reviewer can check it, writing resume
  bullets and project descriptions that hold up, preparing for the project deep-dive interview, and
  keeping your knowledge current after the course ends.

**What this chapter does not claim.** It contains no statistics about recruiters, hiring rates or
salaries, and no interview questions attributed to a company: such numbers are rarely measured well and
change quickly. The descriptions of roles, the rubric and the advice on resumes are editorial judgment,
and are labeled as such. The experiments measure only what can be measured here: the contents of
repositories, evaluation results and the text of resume bullets.

**The experimental setup.** The three listings run on the CPU in a few seconds and need nothing beyond
the course environment. `portfolio_check.py` audits three repositories: a copy of the CI demonstration
of §12.11, a deliberately weak "weekend project", and the same CI demonstration turned into a portfolio
repository. `eval_report.py` reuses the per-question TREC results of Chapter 4 and the statistics
helper `eval_stats.py` of Lab 1.4. `bullet_lint.py` checks eight resume bullets, three of them written
from results measured in Chapters 11 and 12.

**Learning objectives.** By the end of this chapter you will be able to:

1. Scope a capstone that integrates retrieval, tools, security, evaluation and deployment, and say what is
   in and out of scope and why.
2. Plan the build as milestones that each leave a working, deployed system, and score the result against a
   rubric with observable levels.
3. Engineer a repository so that a reviewer can see the problem, the design, the results with their error
   bars, and how to run it, in a few minutes.
4. Generate an evaluation report from per-item results, and link it from the README.
5. Write resume bullets and project descriptions with a number, a baseline and a method, at three lengths,
   without overstating what you did.
6. Prepare for a project deep dive: a one-page dossier, a two-minute and a ten-minute walkthrough, and
   answers that survive several levels of "why?".
7. Keep current with a weekly routine that turns news into decisions about your own systems.

### Priority map

| Topic | Priority | Interview relevance |
|-------|----------|---------------------|
| Capstone scope and architecture | **CORE** | High |
| Milestones as working vertical slices | **ADVANCED** | Medium |
| Rubric and self-assessment | **ADVANCED** | Medium |
| README, results with error bars, ADRs | **CORE** | High |
| Repository hygiene: secrets, large files, locks | **CORE** | Medium |
| Resume bullets and project descriptions | **CORE** | High |
| Project deep-dive preparation | **CORE** | High |
| Staying current | **ADVANCED** | Medium |

Interview relevance is editorial judgment. Our reasoning: a project deep dive is the one interview
conversation built entirely on your own work, so it is where a portfolio helps or hurts most directly.

### How the chapter fits the course

The capstone reuses something from almost every chapter: retrieval and citations (Chapter 6), a
provider-agnostic client (Chapter 7), optionally a fine-tuned or quantized model (Chapter 8), tools with
permissions and human approval (Chapter 9), the production service with authentication, rate limits,
caching and observability (Chapter 11), and the evaluation, CI/CD and deployment of Chapter 12. Its full
design, with the seventeen sections every project has, is
[Project P8](Projects/P8_Enterprise_AI_Assistant.md); this chapter gives the brief, the plan and the
standard it is judged by. The interview material of §13.5 is drilled further in
[Interview Preparation](Interview_Preparation/README.md).

---

## How to Study This Chapter

**The big picture.** You can already build and measure LLM systems. This chapter is about the last two
steps: building one project that puts everything together, and showing your work so that other people
can check it quickly. One idea runs through both halves: **a claim is only as strong as the evidence
next to it**. That applies to a README result, a resume bullet and an interview answer alike.

| Part | Sections | The question it answers |
|---|---|---|
| The capstone | §13.1–13.2 | What should I build, in what order, and how will I know it is good? |
| Showing the work | §13.3–13.4 | How do I make a repository and a resume that a reviewer can check in minutes? |
| The conversation | §13.5 | How do I talk about my project under questioning? |
| After the course | §13.6 | How do I keep my knowledge and my systems current? |

**A reading path in two passes.**

| Pass | Read closely | Skim | Goal | Time |
|---|---|---|---|---|
| 1 — Plan the capstone | §13.1, 13.2 | The variants you did not choose | A written brief, milestones and a rubric for your own project | 3–4 h |
| 2 — Career materials | §13.3, 13.4, 13.5, 13.6 | — | A README, a resume, a dossier and a routine | 8–12 h |

Do pass 1 before you start the capstone (week 21 of the roadmap), and pass 2 while you build it:
the README and the dossier are easiest to write while the decisions are fresh.

**About the experiments.** All three listings run in seconds on the CPU and need nothing beyond the
course environment. Run `portfolio_check.py` on your own repositories as soon as they exist, and
`bullet_lint.py` on your own resume bullets; both are more useful on your work than on ours.

**Jargon buster.**

| Term | Plain meaning |
|---|---|
| Capstone | One final project that combines the skills of the whole course |
| Principal | The authenticated identity of a request: user, tenant and roles |
| Access filter | A condition in the retrieval query that keeps out documents the user may not read |
| Vertical slice | A thin piece of functionality that goes through every layer of the system |
| Walking skeleton | The thinnest vertical slice that is deployed end to end |
| Exit check | The evidence that shows a milestone is really done |
| Rubric | A scoring table with observable descriptions of each level |
| ADR | Architecture Decision Record: one decision, its context and its consequences |
| Model card, datasheet | Short documents describing a model's intended use and evaluation, or a dataset's origin and licence |
| Push protection | GitHub's check that blocks pushes containing secrets |
| Baseline | What a result is compared with: the old version, a simple method, or no system |
| Deep dive | An interview conversation that drills into a project you built |
| Dossier | A one-page summary of a project, prepared for interviews |
| Follow-up ladder | A chain of questions, each asking for evidence the last answer did not give |
| STAR | Situation, Task, Action, Result: a structure for behavioral answers |
| Deprecation, retirement | A provider's notice that a model will stop working, and the date it does |

---

## 13.1 Capstone Brief

> **In plain words.** The capstone is one project that joins everything from the course: a company
> assistant that answers from documents people are allowed to see, cites its sources, takes some actions
> only with approval, and is measured and deployed properly. You choose one of three versions (policy
> documents, customer support, or data questions in SQL), so that your project differs from other
> learners'.

### Why a capstone, and why this one

Each of the projects P1–P7 shows one capability: retrieval, hybrid search, an agent, a workflow, a
fine-tuned model, document intelligence, a gateway. A capstone shows something none of them can: that
you can make the parts work **together**, under the constraints a real organization imposes. The hard
problems live at the seams between components:

- the identity of the user, established at sign-in, must reach the retriever, so that a document the user
  may not read is never retrieved, let alone shown to the model;
- a tool call that changes something must pause for a person's approval in the middle of a streamed
  answer, and resume safely if the approval arrives after a restart;
- the configuration you evaluated must be the configuration you deployed, and a change to any part of it
  (prompt, model, index, code) must pass the same gate;
- when the model provider fails, the user gets a useful answer or an honest message, and the on-call
  engineer gets a trace that shows where it failed.

None of these is difficult alone. Getting all of them right at once, and showing the evidence, is what
separates a demo from a system. That is why the capstone is project P8 of the course: an **end-to-end
enterprise AI assistant with authentication, authorization, monitoring, evaluation and deployment**.
This section is its brief, the document a product team would hand to an engineer; the complete design
is in [Project P8](Projects/P8_Enterprise_AI_Assistant.md).

### The problem

Staff in an organization need answers that come from documents and systems they are allowed to use,
with the sources shown, and they want some routine actions taken for them. Four constraints make this
an engineering problem rather than a prompt:

1. **Permissions.** Users must never receive content they may not see, whether directly, through a
   summary, or through a citation.
2. **Trust.** Every factual answer cites its sources, and the assistant says that it does not know  rather
   than guessing when the sources do not support an answer.
3. **Control.** Actions with side effects run only with a person's approval, and every action is
   recorded.
4. **Accountability.** Quality, latency and cost are measured continuously, and a change ships only when
   the measurements say it is safe.

### Three variants

Pick one variant. They share the architecture and the requirements but differ in data, tools and the
hardest problem, so that two people who take this course do not end up with identical portfolios. All
three use public data whose licence allows the use, and all three run on a laptop with a local model;
a hosted API is optional.

| | A. Policy and guidance assistant | B. Support copilot | C. Analytics assistant |
|---|---|---|---|
| Users | Employees asking about rules and procedures | Support agents answering customers | Analysts asking questions about data |
| Knowledge | Public guidance pages from GOV.UK (Open Government Licence v3.0), split into access groups you define | The documentation of an open-source project with a permissive licence | A relational database: the Chinook sample database (MIT licence) for the demo |
| Actions | Draft a request or ticket, sent only after approval | Look up an order; issue a refund after approval (the fake backend of Chapter 9) | Run a read-only SQL query |
| Authorization | Document-level access lists, enforced in retrieval (§6.10) | Per-tool permissions and per-customer isolation (§9.16, §11.16) | A read-only database role, plus row-level security by region |
| Evaluation labels | Questions you write, each with its gold passage | Scripted conversations with the expected tool calls and outcomes | Spider's 10,181 questions with gold SQL (CC BY-SA 4.0), scored by execution |
| The hard part | Permission-aware retrieval, citations and abstention | Reliable tool use, and injection through retrieved or customer text | Generating safe, correct SQL, and measuring correctness |

A few notes on the variants:

- **Variant A** gives you the cleanest retrieval problem. GOV.UK states that its content is available
  under the Open Government Licence v3.0 "except where otherwise stated", so check each page you download.
  The access groups are yours to invent (for example "all staff", "managers", "HR"): the point is to prove
  that a user in one group never sees another group's documents.
- **Variant B** is the closest to the agent work of Chapter 9. Any customer text, including retrieved
  documentation, is untrusted input to the model, so it is also the best variant for a security deep dive
  (§11.16).
- **Variant C** has the best evaluation labels. Spider (Yu et al., 2018) provides 10,181 questions and
  5,693 unique SQL queries over 200 databases, so you can measure execution accuracy on databases your
  system has never seen, then demonstrate it on Chinook. Spider has been public since 2018, so assume that
  large models have seen it, and treat a very high score with the suspicion of §12.3. The Chinook
  database's customers and employees are fictitious, which makes it safe for a public demo.

> [!WARNING]
> Never use real personal data in a portfolio project, even data you have legitimate access to at work.
> A public repository is permanent: GitHub's own guidance is that after a secret leaks you rotate it,
> because rewritten history "may still be accessible elsewhere". The same holds for personal data, which
> cannot be rotated.

### Functional requirements

Every variant must provide the following. The right-hand column says where the course taught it.

| # | Requirement | Course reference |
|---|---|---|
| F1 | Users sign in (OpenID Connect, or API keys for service clients); every request carries a principal: who, which tenant, which roles | §11.14 |
| F2 | Answers are grounded in retrieved sources with citations; unsupported questions get an abstention | §6.13 |
| F3 | Authorization is applied to data before the model sees it: retrieval filters, tool permissions, database roles | §6.10, §9.16, §11.14 |
| F4 | At least one action tool runs only after a person approves it, and the approval survives a restart | §9.11, §9.13 |
| F5 | Responses stream to the client | §11.4 |
| F6 | Conversation history is stored per user and can be deleted by that user | §11.7 |
| F7 | Users can give feedback on an answer, linked to the trace that produced it | §12.17 |
| F8 | An operator can see traces, evaluation results and cost per day | §11.17, §11.18 |

### Non-functional requirements

The brief deliberately gives no target numbers. A target copied from someone else's system means
nothing on your hardware, model and data. Instead, each requirement says how **you** set the target and
how you check it, and the target you choose goes into the README with the measurement.

| Requirement | How you set the target | How you check it |
|---|---|---|
| Latency: time to first token and total time, at p50 and p95 | Measure the first working slice (milestone M1), then set targets you can defend to a user | A load test at a stated request rate (Chapter 11) |
| Quality: accuracy or faithfulness on your evaluation set | Measure the first full version with a confidence interval; choose a non-inferiority margin for releases | The release gate in CI (§12.9, §12.11) |
| Security: no cross-permission leaks; resistance to prompt injection | Zero tolerated leaks; a block rate you measure on an attack set | An adversarial test set run in CI (§11.16) |
| Cost per answered question | Compute from logged token usage and prices at the time | A daily cost report (§11.17) |
| Degradation when the model provider fails | Decide the fallback: another provider, a smaller model, or a clear message | A fault-injection test (§11.12, §11.13) |
| Privacy of logs | Decide what may be logged and for how long | A test that personal data is redacted (§11.16) |
| Operability | One command to deploy, one step to roll back | A rehearsed rollback, recorded in the README (§12.13) |

### Architecture

```mermaid
flowchart LR
    U["User<br/>(browser or API)"] --> G["Gateway<br/>sign-in, rate limits"]
    G --> A["Assistant API<br/>FastAPI, streaming"]
    A --> O["Orchestrator<br/>answer or act"]
    O --> R["Retriever<br/>hybrid + rerank<br/>access filter"]
    R --> S[("Index and<br/>documents")]
    O --> T["Tools<br/>permission check"]
    T --> Q["Approval<br/>queue"]
    O --> M["Model client<br/>provider-agnostic"]
    M --> H["Hosted API"]
    M --> L["Local model<br/>server"]
    A -.-> OB["Traces, metrics,<br/>cost, feedback"]
    CI["CI: tests,<br/>evaluation gate"] -.-> A
```
*Figure 13.1 — The capstone architecture. Solid arrows carry a request; dotted arrows carry
observations out of the service and releases into it.*

A request flows from left to right:

- **Gateway.** Verifies the token, rate-limits per user and tenant, and turns the token into a
  **principal** (user, tenant, roles). From here on, every function that touches data receives the
  principal as an argument; nothing reads identity from the prompt.
- **Assistant API.** The FastAPI service of Chapter 11: validation, streaming, timeouts, and a trace for
  every request.
- **Orchestrator.** Decides whether to answer from documents, call a tool, or both. In variants A and C
  this can be a fixed workflow; variant B needs an agent loop (§9.1 explains why you should prefer the
  workflow when it suffices).
- **Retriever.** Hybrid search and reranking (Chapters 5 and 6) with the **access filter applied inside
  the query**, as a metadata filter, so that forbidden documents are never candidates. Filtering after
  retrieval is weaker (see the note below), and filtering in the prompt is not a security boundary at all.
- **Tools.** Each tool checks the principal's permissions itself and refuses calls the user could not
  make directly; tools with side effects go to the approval queue (Chapter 9).
- **Model client.** The provider-agnostic layer of §7.4, with a hosted API and a local model server
  behind the same interface, so the fallback of the degradation requirement is a configuration change.
- **Observability and CI.** Traces, metrics, cost and feedback leave the service (dotted arrow out); only
  a configuration that passed the evaluation gate enters it (dotted arrow in).

> [!IMPORTANT]
> **Interview focus:** "Where do you enforce permissions in a RAG system?" The answer that holds up: in
> the retrieval query and in every tool, using the authenticated principal, never in the prompt and
> never by asking the model to hide things. Be ready to explain why filtering after retrieval is weaker:
> the top-k list was cut before the filter, so a user can receive too few results or none; and every step
> before the filter (caches, rerankers, logs) handles documents the user may not see, so one forgotten
> filter becomes a leak.

### Scope: one thing deep

A capstone that does everything at the same depth reads as a checklist. Choose **one area to take
further than the rest**, measure it carefully, and make it the centre of your write-up and your
interview story. Good choices, each with a measurement that would make it convincing:

| Deep area | What "deep" means | The measurement |
|---|---|---|
| Evaluation | A judge validated against your own human labels; a release gate with slices | Judge agreement with people, and its biases (§12.5) |
| Retrieval | An ablation of chunking, hybrid search and reranking on your data | Recall and answer quality with confidence intervals (§6.14) |
| Serving cost | A quantized local model against a hosted API at equal quality | Cost per answered question and latency at a stated load (§8.14, §11.17) |
| Security | A red-team suite: injection, data exfiltration, permission probing | Attack success rate before and after each defense (§11.16) |
| Agents | Tool-use reliability with recovery and approval | Task success and its variance over repeated runs (§9.14) |

Equally important is what you leave out, stated in the README: a polished front end, several clouds, a
custom model trained from scratch, multi-region deployment. Leaving these out is a decision, and
stating it shows judgment.

### Definition of done

The capstone is done when all of the following are true, and each has evidence in the repository:

1. A user in one access group cannot obtain content from another, shown by an automated test that tries.
2. The evaluation set has a documented source, labeling rules, a split you did not tune on, and a size
   whose error bars you report (§12.3).
3. Every merge runs fast tests and the evaluation gate; a failing gate blocks the merge (§12.11).
4. The system deploys with one command and rolls back with one step, and you have rehearsed both.
5. A trace for any request shows retrieval, model calls, tool calls, tokens and latency.
6. The README answers the reviewer's questions of §13.3, with results that carry error bars.
7. You can give the two-minute and ten-minute walkthroughs of §13.5 without notes.

> **Key takeaways**
> - The hard part of the capstone is the seams: identity reaching retrieval, approvals surviving restarts,
>   the evaluated configuration being the deployed one.
> - Enforce permissions in the retrieval query and in every tool, using the authenticated principal; never
>   in the prompt.
> - Set non-functional targets from your own measurements, not copied numbers, and write them in the
>   README with the measurement.
> - Take one area deeper than the rest and measure it carefully; it becomes the centre of your interview
>   story.
> - Use only public data whose licence allows your use, and never real personal data.

---

## 13.2 Milestones & Rubric

> **In plain words.** Build the capstone as a series of thin, complete versions rather than one layer at a
> time. The first version does almost nothing but goes through every part and is deployed; each later step
> adds a capability and the evidence that it works. A rubric then lets you, and other people, judge the
> result from what is in the repository.

### Build in vertical slices

The most common way to fail a project like this is to build it in layers: first the ingestion
pipeline, perfected; then the retriever; then the agent; and in the last week, the authentication,
the deployment and the evaluation. Each layer works alone, the integration fails at the end, and there
is no time left to measure anything.

Build in **vertical slices** instead. The first milestone is the thinnest possible system that goes
through every layer and is deployed, often called a *walking skeleton*: a signed-in user sends a
question, the service retrieves one document, calls a model, streams an answer, records a trace, and a
CI pipeline deploys it. It does almost nothing useful, but every seam already exists. Each later
milestone thickens the system and adds evidence, and at the end of every milestone the system is
deployed and measured.

```mermaid
flowchart TB
    subgraph B1["Build the core"]
        direction LR
        M0["M0<br/>Walking skeleton"] --> M1["M1<br/>First slice"] --> M2["M2<br/>Evaluation gate"]
    end
    subgraph B2["Make it safe, then ship"]
        direction LR
        M3["M3<br/>Security"] --> M4["M4<br/>Hardening"] --> M5["M5<br/>Ship and document"]
        M5 --> M6["M6<br/>Deep area and<br/>retrospective"]
    end
    B1 --> B2
```
*Figure 13.2 — Capstone milestones. Every milestone ends with a deployed system and new evidence, never
with code that is "almost done".*

The order matters. Evaluation (M2) comes before security and hardening because every later change
needs the gate to prove it did no harm. Security (M3) comes before hardening (M4) because caching and
fallbacks are exactly the places where a permission check is easiest to bypass: a cached answer computed
for one user must not be served to another, and a fallback model must receive the same filtered context.

### The milestones

The hours column is a plan, not a measurement: it assumes you reuse your P1–P7 code, and starting from
nothing roughly doubles it. About 55–70 hours in all is more than the 26-week roadmap can hold at 10–12
hours a week, so it
schedules M0–M2 inside the 26 weeks, starting in week 21, and M3–M6 in its five-week extension. With 15
or more hours a week, the whole capstone fits inside the 26 weeks.

| Milestone | Goal | Deliverables | Exit check (the evidence) | Hours |
|---|---|---|---|---|
| **M0** Walking skeleton | Every layer exists and deploys | Repository, lock file, one test, container, CI, a signed-in "echo" endpoint | CI is green on the main branch; one command starts the system | 6–8 |
| **M1** First slice | One kind of question works end to end | Retrieval with the access filter, citations, streaming, traces; 30–50 hand-written questions | A trace for a real question; the first accuracy number, with its (wide) interval | 10–12 |
| **M2** Evaluation gate | Changes are measured before they ship | An evaluation set sized with the power calculation of §12.3, labeling rules, a dev/test split, a gate in CI | A deliberately bad change is blocked by CI, as in §12.11 | 10–12 |
| **M3** Security | Permissions and injection are tested, not assumed | Authorization in retrieval and tools, the approval flow, an adversarial test set | Permission tests pass; attack success rate measured before and after defenses | 8–10 |
| **M4** Hardening | The system degrades gracefully and its costs are known | Rate limits, caching, timeouts, a fallback model, cost tracking | A load test at a stated rate; a fault-injection run; cost per answered question | 8–10 |
| **M5** Ship and document | A stranger can understand, run and judge it | Deployment manifests, README, ADRs, the evaluation report, a short demo recording | `portfolio_check.py` passes (§13.3); a rollback rehearsed | 6–8 |
| **M6** Deep area | One part of the system is studied properly | The deep-area experiment of §13.1 and a written retrospective | A report with measurements and confidence intervals | 8–10 |

Two rules keep the plan honest:

1. **A milestone is done when its exit check is green, not when its code is written.** If M2's gate cannot
   block a bad change, M2 is not done, however much evaluation code exists.
2. **Cut scope, not milestones.** When time runs short, drop a feature (a second tool, a second document
   type), never the evaluation gate, the permission tests or the README. Those are what a reviewer judges.

> [!TIP]
> Keep a decision log from the first day: one line per decision, with the date and the reason. It
> costs a minute a day and becomes the raw material for your ADRs (§13.3) and for the "why did you…"
> questions of the deep-dive interview (§13.5). Reasons are hard to reconstruct a month later.

### The rubric

A rubric turns "is it good?" into observable questions. The one below has nine dimensions and four
levels. Level 1 means the dimension is missing, so the table describes levels 2–4. The levels are
editorial judgment about what distinguishes a demo (2) from solid work (3) and from work that would
stand out in a review (4); the descriptors are written so that someone other than the author can check
them from the repository.

| Dimension | 2 — Basic | 3 — Solid | 4 — Strong |
|---|---|---|---|
| Problem and scope | A feature list | A problem, users and constraints; what is out of scope | Scope decisions justified by the constraints, and revisited with evidence |
| Architecture and trade-offs | A diagram | A diagram with the data flow and identity flow explained | Alternatives considered and recorded in ADRs, with the reason each lost |
| Answer quality | Example answers | Accuracy or faithfulness on a labeled set, with intervals | Error analysis by slice, with the fixes it led to measured |
| Evaluation rigor | A score on a few examples | A documented set, a split, confidence intervals, a gate in CI | Set size from a power calculation; judges validated against people; contamination checked |
| Security and privacy | Secrets in environment variables | Authorization in retrieval and tools, tested; personal data redacted in logs | A measured adversarial suite; a threat model; least-privilege credentials everywhere |
| Reliability and operations | Runs locally | Timeouts, retries and a fallback; traces; one-command deploy | Fault injection, a rehearsed rollback, alerts tied to user-visible symptoms |
| Cost and latency | Not measured | Measured at a stated load, with p50 and p95 | Optimized with measured trade-offs (caching, model size, batching) at equal quality |
| Code and tests | Code that runs | Typed code, unit tests with a scripted model, a lock file, CI | Tests for each failure the system has had; clean module boundaries |
| Documentation and communication | A README that says what it is | The README of §13.3, with results and limitations | A reader can reproduce the main result from the README alone |

How to use it:

- **Score with evidence.** For every score, write the file or the log line that justifies it. A score
  without evidence is a 2 at best.
- **Get a cold read.** Ask someone who has not seen the project to score it from the repository alone,
  without your explanations. Where their score is lower than yours, the evidence exists but cannot be
  found, which is a documentation problem you can fix.
- **Do not average.** A total hides the dimensions that matter most. A reasonable bar for a capstone you
  show employers: no dimension at 1; evaluation, security, and documentation at 3 or above; and your deep
  area at 4.

> [!WARNING]
> Five failure patterns account for most weak capstones, in our editorial judgment:
> **demo-ware** (it works on the three questions in the video and nowhere else); **notebook-only**
> (no service, no tests, nothing to deploy); **an evaluation set written after the tuning**, so it
> measures what was tuned (§12.3); **permissions in the prompt** ("do not reveal HR documents to
> non-HR users"), which is not access control; and **unmeasured claims** ("fast", "accurate",
> "secure") in the README.

> **Key takeaways**
> - Start with a deployed walking skeleton; end every milestone with a deployed, measured system.
> - Build the evaluation gate before security and hardening, so every later change is checked.
> - A milestone is done when its exit check passes, not when its code is written; when time runs short,
>   cut features, not evidence.
> - Score the rubric with evidence, get a cold read from someone else, and do not average the dimensions.

---

## 13.3 Portfolio Engineering

> **In plain words.** Reviewers have a few minutes and a few questions: what is it, does it work, how is
> it built, can I run it, is it serious, is anything wrong. Portfolio engineering means arranging the
> evidence you already have so that each question is answered at once, and removing the things that look
> careless, such as committed secrets.

### What a reviewer looks for

Someone reviewing your repository, whether an engineer screening applicants or an interviewer preparing
for a conversation with you, has limited time and a handful of questions. In our editorial judgment the
questions are nearly always the same, and a repository either answers them on its first screen or makes
the reader dig:

1. **What is this, and what problem does it solve?**
2. **Does it work, and how do you know?** Results, compared with something, with error bars.
3. **How is it built, and why that way?** An architecture diagram and the key decisions.
4. **Can I run it?** One block of commands that works on a fresh machine.
5. **Is the engineering serious?** Tests, CI, a lock file, a licence, a clean history.
6. **Is anything wrong?** Committed secrets, committed `.env` files, huge binaries, claims without
   evidence.

Treat the repository like a product whose user is that reviewer. "Portfolio engineering" means making
the evidence you already have easy to find and impossible to doubt. It is a few hours of work that
decides whether weeks of engineering are seen.

```mermaid
flowchart TB
    Q1["What is it?"] --> R1["Title and<br/>one-line pitch"]
    Q2["Does it work?"] --> R2["Results with<br/>error bars"]
    Q3["How is it built?"] --> R3["Architecture<br/>and ADRs"]
    Q4["Can I run it?"] --> R4["Quickstart"]
    Q5["Is it serious?"] --> R5["Tests, CI,<br/>lock file, licence"]
    Q6["Anything wrong?"] --> R6["Limitations;<br/>no secrets"]
```
*Figure 13.3 — Each question a reviewer brings is answered by one part of the repository.*

### The README

The README is the answer sheet for those questions. A structure that works for every project in this
course:

```text
# Project name                       one line: what it does, for whom
## Problem                           why it matters; the constraints that make it hard
## Results                           a table: your system vs a baseline, with 95% intervals;
                                     how it was measured (data, size, model, date); link to the report
## Architecture                      a diagram, then one paragraph per component and the data flow
## Quickstart                        copy-paste commands; the tests run without network or API keys
## Design decisions                  links to ADRs (docs/adr/): what was considered and why it lost
## Limitations                       what it does not do, where the numbers do not apply
## License                           the code licence, and the terms of any data you used
```

Three habits make the difference between a README that is read and one that is skimmed:

- **Results come before architecture.** A reader decides whether to keep reading from the results.  Put
  the headline numbers near the top, with the baseline, the interval and the conditions of the measurement
  in the same table.
- **Every number has a source.** Link the results table to the evaluation report and to the script that
  produced it. If a number came from a simulation or a CPU run with a small model, say so next to it.
- **Limitations are a strength.** "Nine abbreviation questions make that slice's estimate very  uncertain"
  tells the reader that you understand your own evidence. Reviewers trust a README that states its limits
  more than one that has none.

### Listing: auditing a repository

The first listing automates the mechanical part of the review. It looks for the README and its
sections, an error bar in the README, a lock file, tests, a CI workflow, a licence, an evaluation, a
committed `.env` file, a few common secret formats, and files over 10 MiB:

```python
"""portfolio_check.py — audit a project repository for what a reviewer checks in the first few minutes:
a README that answers their questions, results with error bars, a lock file, tests, CI, a license, an
evaluation, and no secrets or huge files in the history's future. Usage: python portfolio_check.py REPO..."""
import re
import sys
from pathlib import Path

README_SECTIONS = {      # what a reader looks for -> words that count in a heading
    "problem": ("problem", "why", "overview", "what it does"),
    "architecture": ("architecture", "design", "how it works"),
    "results": ("results", "evaluation", "metrics"),
    "how to run": ("quickstart", "quick start", "getting started", "run", "setup", "install"),
    "limitations": ("limitations", "known issues", "trade-offs", "future work"),
}
SECRETS = {
    "AWS access key ID": r"\bAKIA[0-9A-Z]{16}\b",
    "Anthropic API key": r"\bsk-ant-[A-Za-z0-9_-]{20,}",
    "OpenAI-style API key": r"\bsk-(?:proj-)?[A-Za-z0-9]{32,}",
    "Hugging Face token": r"\bhf_[A-Za-z0-9]{30,}",
    "private key": r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
}
SKIP = {".git", ".venv", "venv", "node_modules", "__pycache__"}
LOCKS = ("uv.lock", "poetry.lock", "pdm.lock", "requirements.lock", "package-lock.json")
BIG_MB = 10


def files(repo: Path) -> list[Path]:
    return [p for p in repo.rglob("*") if p.is_file() and not SKIP & set(p.relative_to(repo).parts)]


def audit(repo: Path) -> list[tuple[bool, str]]:
    all_files = files(repo)
    names = {p.relative_to(repo).as_posix() for p in all_files}
    readme = repo / "README.md"
    text = readme.read_text(encoding="utf-8") if readme.exists() else ""
    headings = " ".join(re.findall(r"^#{1,4} (.+)$", text, re.M)).lower()
    checks = [(readme.exists(), "README.md")]
    for section, words in README_SECTIONS.items():
        checks.append((any(w in headings for w in words), f"README section: {section}"))
    checks += [
        (bool(re.search(r"95% CI|confidence interval|±|\(\d\.\d+[–-]\d\.\d+\)", text)),
         "README results carry error bars"),
        (any(n.split("/")[-1] in LOCKS for n in names), "dependencies locked"),
        (any(re.search(r"(^|/)tests?/|(^|/)test_\w+\.py$", n) for n in names), "tests"),
        (any(n.startswith(".github/workflows/") for n in names), "CI workflow"),
        (any(n.split("/")[-1].upper().startswith(("LICENSE", "COPYING")) for n in names), "license"),
        (any(re.search(r"(^|/)evals?/", n) for n in names), "evaluation set or report"),
        (".env" not in names, "no .env file committed"),
    ]
    found = []
    for path in all_files:
        if path.stat().st_size < 1_000_000:
            content = path.read_text(encoding="utf-8", errors="ignore")
            found += [f"{kind} in {path.relative_to(repo).as_posix()}" for kind, rx in SECRETS.items()
                      if re.search(rx, content)]
    checks.append((not found, "no secrets: " + "; ".join(found) if found else "no secrets"))
    big = [f"{p.relative_to(repo).as_posix()} ({p.stat().st_size / 2**20:.0f} MiB)" for p in all_files
           if p.stat().st_size > BIG_MB * 2**20]
    checks.append((not big, "no files over 10 MiB: " + ", ".join(big) if big else "no files over 10 MiB"))
    return checks


for repo in map(Path, sys.argv[1:]):
    checks = audit(repo)
    print(f"{repo.name}: {sum(ok for ok, _ in checks)} of {len(checks)} checks pass")
    for ok, what in checks:
        print(f"  {'ok  ' if ok else 'FAIL'}  {what}")
    print()
```

The README check reads only headings and accepts several common names for each section (a "Quickstart"
counts as "how to run"). The error-bar check accepts "95% CI", "confidence interval", "±" or an interval
written as `(0.617–0.700)`. The secret patterns cover AWS access key IDs, Anthropic, OpenAI-style and
Hugging Face tokens, and private keys. We run it on three repositories: `ci_demo`, a copy of the CI
demonstration of §12.11; `weekend_rag`, a deliberately weak project of the kind many portfolios contain;
and `question_classifier`, the same code as `ci_demo` turned into a portfolio repository.

```bash
python portfolio_check.py fixtures/ci_demo fixtures/weekend_rag fixtures/question_classifier
```

Output:

```text
ci_demo: 7 of 15 checks pass
  FAIL  README.md
  FAIL  README section: problem
  FAIL  README section: architecture
  FAIL  README section: results
  FAIL  README section: how to run
  FAIL  README section: limitations
  FAIL  README results carry error bars
  ok    dependencies locked
  ok    tests
  ok    CI workflow
  FAIL  license
  ok    evaluation set or report
  ok    no .env file committed
  ok    no secrets
  ok    no files over 10 MiB

weekend_rag: 1 of 15 checks pass
  ok    README.md
  FAIL  README section: problem
  FAIL  README section: architecture
  FAIL  README section: results
  FAIL  README section: how to run
  FAIL  README section: limitations
  FAIL  README results carry error bars
  FAIL  dependencies locked
  FAIL  tests
  FAIL  CI workflow
  FAIL  license
  FAIL  evaluation set or report
  FAIL  no .env file committed
  FAIL  no secrets: AWS access key ID in .env
  FAIL  no files over 10 MiB: data/index.faiss (12 MiB)

question_classifier: 15 of 15 checks pass
  ok    README.md
  ok    README section: problem
  ok    README section: architecture
  ok    README section: results
  ok    README section: how to run
  ok    README section: limitations
  ok    README results carry error bars
  ok    dependencies locked
  ok    tests
  ok    CI workflow
  ok    license
  ok    evaluation set or report
  ok    no .env file committed
  ok    no secrets
  ok    no files over 10 MiB
```

**Reading the results.**

- **`ci_demo` passes 7 of 15**, and seven of its eight failures concern the README: there is none. The
  repository has everything a reviewer wants to see (a lock file, tests that run without a key, a CI
  workflow with an evaluation gate, no secrets), yet a visitor sees a folder of files with no explanation,
  and no licence that would let anyone reuse them.
- **`weekend_rag` passes 1 of 15.** Its README is two sentences ending "It works really well!", with no
  results to support it. Worse, it commits a `.env` file containing an AWS access key ID, and a 12 MiB
  vector index. The key in the fixture is the example key from AWS's documentation, so it is harmless; a
  real one would have to be revoked at once (see below). The index is under GitHub's limits (a warning
  above 50 MiB, a hard block above 100 MiB), which is why the audit sets its own stricter bar: an index is
  a build artifact, and every committed version stays in the history forever.
- **`question_classifier` passes 15 of 15.** Its code is identical to `ci_demo`. The difference is a
  README, a licence, a `.gitignore`, one ADR and the evaluation report of the next listing: a few hours of
  writing, not of engineering.

> [!NOTE]
> The audit checks that evidence **exists**, not that it is **good**. A README with a "Results" heading
> and a "±" in it passes, whatever the numbers mean. Use the script to catch what is missing before a
> reviewer does; use the rubric of §13.2, and a cold read by another person, to judge the rest.

### Results with error bars: the evaluation report

A results table in a README should be short, but the reader who wants detail needs somewhere to go.
The second listing turns two evaluation runs, each a list of per-item results, into the Markdown report
that the README links to: accuracy with Wilson intervals for each slice, the difference, and the paired
counts of items fixed and broken, then the overall paired comparison. It reuses `eval_stats.py` from
Lab 1.4.

```python
"""eval_report.py — turn two evaluation runs (per-item results) into the Markdown report a portfolio
README links to: accuracy with intervals, per slice, and a paired comparison that says what changed.
Usage: python eval_report.py BASELINE.json CANDIDATE.json > report.md
Each file is a list of {"id", "slice", "correct"}, as written by the evaluation of §12.11."""
import json
import sys
from pathlib import Path

import numpy as np

from eval_stats import mcnemar, paired_bootstrap_diff, wilson_interval


def load(path: str) -> dict[str, dict]:
    return {row["id"]: row for row in json.loads(Path(path).read_text())}


def interval(hits: np.ndarray) -> str:
    lo, hi = wilson_interval(int(hits.sum()), len(hits))
    return f"{hits.mean():.3f} ({lo:.3f}–{hi:.3f})"


base, cand = load(sys.argv[1]), load(sys.argv[2])
assert base.keys() == cand.keys(), "the runs must cover the same items"
ids = sorted(base)
a = np.array([base[i]["correct"] for i in ids], dtype=bool)
b = np.array([cand[i]["correct"] for i in ids], dtype=bool)
slices = np.array([base[i]["slice"] for i in ids])

diff, lo, hi, _ = paired_bootstrap_diff(a, b)
broken, fixed, p = mcnemar(a, b)              # (right only in A, right only in B, p)
print(f"## Evaluation report: {Path(sys.argv[2]).stem} against {Path(sys.argv[1]).stem}\n")
print(f"{len(ids)} items, scored as correct or not; intervals are 95% (Wilson for accuracy, "
      "paired bootstrap\nfor differences).\n")
print("| Slice | n | Baseline | Candidate | Difference | Fixed | Broken |")
print("|---|---|---|---|---|---|---|")
for name in [*sorted(set(slices)), "all"]:
    m = slices == name if name != "all" else np.ones(len(ids), dtype=bool)
    label = f"**{name}**" if name == "all" else name
    change = b[m].mean() - a[m].mean()
    print(f"| {label} | {m.sum()} | {interval(a[m])} | {interval(b[m])} | {change:+.3f} "
          f"| {int((~a[m] & b[m]).sum())} | {int((a[m] & ~b[m]).sum())} |")
print(f"\nOverall difference {diff:+.3f} (95% CI {lo:+.3f} to {hi:+.3f}); {fixed} items fixed, "
      f"{broken} broken, McNemar p = {p:.2g}.")
```

We run it on the per-question TREC results of Chapter 4: the prompt that was median on the development
split (v1) against the one that was best on it (v2), 500 test questions, scored by the
Qwen2.5-0.5B-Instruct model of that chapter. The report is written straight into the repository:

```bash
python eval_report.py data/v1_median_prompt.json data/v2_best_on_dev.json > evals/report.md
```

Output (`evals/report.md`):

```text
## Evaluation report: v2_best_on_dev against v1_median_prompt

500 items, scored as correct or not; intervals are 95% (Wilson for accuracy, paired bootstrap
for differences).

| Slice | n | Baseline | Candidate | Difference | Fixed | Broken |
|---|---|---|---|---|---|---|
| ABBR | 9 | 0.889 (0.565–0.980) | 0.000 (0.000–0.299) | -0.889 | 0 | 8 |
| DESC | 138 | 0.804 (0.730–0.862) | 0.674 (0.592–0.746) | -0.130 | 1 | 19 |
| ENTY | 94 | 0.479 (0.381–0.579) | 0.457 (0.360–0.558) | -0.021 | 4 | 6 |
| HUM | 65 | 0.892 (0.794–0.947) | 0.923 (0.832–0.967) | +0.031 | 2 | 0 |
| LOC | 81 | 0.704 (0.597–0.792) | 0.877 (0.787–0.932) | +0.173 | 14 | 0 |
| NUM | 113 | 0.451 (0.363–0.543) | 0.407 (0.321–0.499) | -0.044 | 12 | 17 |
| **all** | 500 | 0.660 (0.617–0.700) | 0.626 (0.583–0.667) | -0.034 | 33 | 50 |

Overall difference -0.034 (95% CI -0.070 to +0.002); 33 items fixed, 50 broken, McNemar p = 0.079.
```

**Reading the report.** The overall line alone would mislead in both directions. The overall
difference of −0.034 is not significant (95% CI −0.070 to +0.002; McNemar p = 0.079), so a reader might
conclude "no real change". The slices say otherwise: the abbreviation slice lost 8 of its 9 answers
and fixed none, description questions lost 19 and fixed 1, while location questions gained 14 with
none broken. The intervals also show where the evidence is thin: the abbreviation baseline of 0.889 has
an interval from 0.565 to 0.980, because nine items cannot pin an accuracy down. These are the same
numbers as the regression suite of §12.9, as they must be: the report is a presentation of that
analysis, not a new one.

The **Fixed** and **Broken** columns are the paired information that a comparison of two accuracies
throws away. Two prompts with the same accuracy can disagree on many items; a reader of your README
should be able to see whether a change moved a few items or reshuffled hundreds.

> [!TIP]
> Generate the report in CI, from the same files the gate reads, and commit it with the change it
> describes. A report typed by hand drifts from the results the first time someone re-runs the
> evaluation and forgets to update it.

### Architecture Decision Records

An **Architecture Decision Record** (ADR) is a short document that records one decision: its context,
the decision itself, and its consequences. The format comes from Michael Nygard's 2011 post
*Documenting Architecture Decisions*, which proposed five parts: a title, the context ("the forces at
play"), the decision, a status (proposed, accepted and so on) and the consequences. Here is the one in
`question_classifier`:

```text
# 1. Release gate policy

Status: accepted

## Context
Prompt changes are frequent and small; the evaluation set has 500 items with slices of 9 to 138.

## Decision
Block a change if the paired 95% CI of the overall difference reaches below -2 points, if any slice
falls by 20 points or more with at least three items broken, or if a must-pass item fails.

## Consequences
Small slices are protected by an effect-size rule, not by significance. A real 1-point loss usually
passes, which is accepted: the margin is the largest loss the product can absorb.
```

For a portfolio, ADRs do two jobs. They show judgment, because a decision with its alternatives and
consequences is evidence that you thought about trade-offs rather than followed a tutorial. And they
prepare you for the interview: "why did you…?" questions (§13.5) are answered by the context and
consequences you wrote down when the reasons were fresh. Keep them short (half a page), number them,
and do not rewrite accepted ones: a common convention is that a later decision supersedes an earlier
one, and both stay in the repository.

Four to eight ADRs are enough for a capstone. Good candidates are the decisions an interviewer is
likely to question: workflow or agent; where authorization is enforced; which model, hosted or local;
the release gate policy; the chunking strategy; what is logged and for how long.

### Model cards and data notes

If your project fine-tunes or selects a model, add a short **model card**: intended use and uses that
are out of scope, the evaluation data, the results by slice, and the known limitations. The idea comes
from Mitchell et al., *Model Cards for Model Reporting* (FAT* 2019). The companion idea for data is
Gebru et al., *Datasheets for Datasets* (2018): why the dataset exists, what it contains, how it was
collected and labeled, and its licence. In a portfolio, half a page of each in `docs/` is enough; what
matters is that the questions are answered, not the format.

### Repository hygiene

A few problems look careless to any reviewer, and they are cheap to prevent from the first commit.

**Secrets.** Add `.env` to `.gitignore` before the first commit, and commit a `.env.example` that lists
the variable names with no values. GitHub's push protection for users is enabled by default and stops
you from pushing secrets in the formats it supports to public repositories; do not rely on it alone.
Add a secret scanner to a pre-commit hook (the `pre-commit` framework runs hooks in any language;
Gitleaks is a widely used scanner, now maintained for security fixes only). If a secret does reach a
remote repository, GitHub's guidance is unambiguous: **first revoke or rotate the secret**. Rewriting
history alone does not help, because "the commits with sensitive data may still be accessible
elsewhere", in forks and clones.

> [!CAUTION]
> A leaked cloud or model-provider key can run up charges or expose data before you notice that it
> was pushed. Rotate first, then clean up. And never put an unrestricted key behind
> a public demo: use a local model, or a key with a low spending limit if your provider supports one.

**Large files.** GitHub warns about files over 50 MiB and blocks files over 100 MiB, recommends Git LFS
for files beyond that limit, and recommends keeping repositories small (ideally under 1 GB). For an AI
project the better rule is simpler: do not commit generated artifacts at all. Indexes, model weights,
embeddings and evaluation caches are rebuilt by scripts; commit the scripts, pin the data versions and
record checksums, and publish large artifacts as release assets or on a model hub.

**Locks and licences.** Commit the lock file and install from it in CI (`uv sync --locked`, §12.12), so
that "it works on my machine" is checked by every merge. Add a licence file: without one, default
copyright applies, and others may read your code but have no permission to reuse it. Datasets keep
their own terms, so say which data you used and under which licence.

**History.** Small commits with messages that say why are evidence of how you work. A single commit
named "final" containing the whole project tells a reviewer nothing, and makes them wonder where the
code came from.

### Your GitHub profile

GitHub lets you pin up to six repositories and gists, combined, on your profile, and shows a profile
README if you create a public repository named exactly like your username with a `README.md` at its
root. Use both:

- **Pin** the capstone first, then your two or three strongest projects, chosen for the roles you want
  (§13.4), not your most recent ones.
- **Write three lines** in the profile README: what you build, the one result you are proudest of  (with
  its number), and a link to the capstone.
- **Show it working.** A short screen recording or animated image at the top of each pinned README  shows
  the system working in seconds, and does not break when a free hosting tier changes. A hosted demo is a
  bonus, not a requirement: at the time of writing, Hugging Face Spaces gives free Spaces 2 vCPUs and
  16 GB of memory, puts them to sleep when unused, and lists Gradio and Docker Spaces as requiring a paid
  plan to create. Check current terms before you plan around any free tier.

> **Key takeaways**
> - The audit passed 7 of 15 checks for a well-engineered repository without a README, 1 of 15 for a
>   typical weekend project, and 15 of 15 for the same code with documentation added.
> - Put results near the top of the README, with the baseline, the interval and the measurement
>   conditions, linked to a generated report.
> - The per-slice report showed what the overall number hid: a non-significant −3.4-point change that
>   broke 8 of 9 abbreviation answers.
> - Record key decisions as short ADRs; they show judgment and prepare your interview answers.
> - If a secret leaks, revoke or rotate it first; do not commit generated artifacts or `.env` files.

---

## 13.4 Resume & Project Descriptions

> **In plain words.** A resume line is believable when it says what you built, what changed (from what to
> what), and how you measured it. Vague verbs and big adjectives hide the work. Every number must be one
> you can reproduce from your own repository, because the interview will ask.

### What a resume is for

A resume does not get you a job. Its only job is to earn a conversation, and then to give that
conversation good material. Both jobs depend on the same property: every line should be **specific
enough to be interesting and concrete enough to be checked**. A reviewer who reads "improved release
quality" learns nothing; one who reads "blocked a prompt change that broke 8 of 9 abbreviation answers
on 500 test questions" learns what you built, how you measured it, and what to ask you about.

This course assumes you are an experienced backend or full-stack engineer moving into AI engineering.
That background is an asset, not something to hide: queues, caching, rate limits, observability,
database design and deployment are exactly the parts of LLM systems that demos skip and production
needs. The resume's task is to connect that experience to the new work truthfully, not to inflate the
AI experience you have.

### The anatomy of a strong bullet

A strong bullet has five parts. Not every bullet needs all five, but each missing part should be a
choice:

| Part | Question it answers | Example (from bullet 1 below) |
|---|---|---|
| Action and object | What did you build or do? | "Built a CI gate for prompt changes" |
| Method | How, in one or two technical words? | an overall test plus a per-slice check: "not significant … but it broke 8 of 9 abbreviation answers" |
| Result | What changed, as a number? | "blocked a candidate dropping from 66.0% to 62.6%" |
| Baseline | Compared with what? | the production prompt at 66.0% |
| Conditions | Measured how, on what? | "on 500 test questions", "95% CI −7.0 to +0.2 pts" |

The baseline is the part most often missing, and without it a number is unreadable: "accuracy by 40%"
could mean from 50% to 70% (a relative gain of 40%) or from 30% to 70% (a gain of 40 points), or
anything else. Write both ends: **from X to Y**.

### Listing: checking bullets

The third listing applies these rules mechanically. Each check is a regular expression: a digit for
"a number", words such as *from*, *vs* and *than* for "a baseline", a list of measurement words for
"how it was measured", and lists of vague verbs and empty superlatives:

```python
"""bullet_lint.py — check resume bullets for what makes a reviewer believe them: a number, the baseline
it is compared with, how it was measured, and no vague verbs or empty superlatives.
Heuristics, not judgment: a bullet that passes can still be dull, and one that fails can be fixed."""
import re
import textwrap

VAGUE = r"\b(worked on|helped|responsible for|involved in|leveraged|leveraging|utilized|various|etc)\b"
HYPE = r"\b(state-of-the-art|cutting-edge|best-in-class|world-class|revolutioni[sz]e\w*|seamless\w*)\b"
MEASURED = r"\b(on \d[\d,]* \w+|CI|interval|p = |measured|simulated|held-out|test set|A/B)\b"
CHECKS = {
    "a number": lambda b: re.search(r"\d", b),
    "a baseline (from X to Y, X vs Y)": lambda b: re.search(r"\b(from|vs|versus|than|instead of)\b", b),
    "how it was measured": lambda b: re.search(MEASURED, b),
    "no vague verbs": lambda b: not re.search(VAGUE, b, re.I),
    "no empty superlatives": lambda b: not re.search(HYPE, b, re.I),
    "one or two lines (60-240 characters)": lambda b: 60 <= len(b) <= 240,
}

BULLETS = [   # the first three use results measured in this course; the rest are common drafts
    "Built a CI gate for prompt changes that blocked a candidate dropping from 66.0% to 62.6% on 500 "
    "test questions: the overall drop was not significant (95% CI -7.0 to +0.2 pts), but it broke 8 of "
    "9 abbreviation answers.",
    "Simulated static vs continuous batching from decode-step times measured on a CPU: at 0.08 "
    "requests/s, throughput rose from 7.0 to 11.4 tokens/s and p95 time to first token fell from "
    "2,553 s to 221 s.",
    "Showed in 4,000 simulated A/B tests that stopping at the first p < 0.05 raised false winners from "
    "4.7% to 32.3%, and replaced it with a corrected boundary (4.2%).",
    "Worked on a cutting-edge RAG chatbot using LangChain and GPT.",
    "Improved accuracy by 40%.",
    "Cut LLM costs by 60% and latency by 45% with caching, quantization and batching.",
    "Responsible for leveraging state-of-the-art LLMs to revolutionize customer support across "
    "various teams.",
    "Reduced latency.",
]

for n, bullet in enumerate(BULLETS, 1):
    failed = [name for name, check in CHECKS.items() if not check(bullet)]
    print(textwrap.fill(bullet, 104, initial_indent=f"{n}. ", subsequent_indent="   "))
    verdict = f"{len(CHECKS) - len(failed)} of {len(CHECKS)}"
    if failed:
        verdict += "; missing: " + ", ".join(failed)
    print(textwrap.fill(verdict, 104, initial_indent="   -> ", subsequent_indent="      ") + "\n")
```

The first three bullets are written from results measured in this course: the release gate of
§12.11 (the per-slice report of §13.3), the batching simulation of §11.11, and the A/B-test simulation
of §12.17. The other five are typical first drafts.

```bash
python bullet_lint.py
```

Output:

```text
1. Built a CI gate for prompt changes that blocked a candidate dropping from 66.0% to 62.6% on 500 test
   questions: the overall drop was not significant (95% CI -7.0 to +0.2 pts), but it broke 8 of 9
   abbreviation answers.
   -> 6 of 6

2. Simulated static vs continuous batching from decode-step times measured on a CPU: at 0.08 requests/s,
   throughput rose from 7.0 to 11.4 tokens/s and p95 time to first token fell from 2,553 s to 221 s.
   -> 6 of 6

3. Showed in 4,000 simulated A/B tests that stopping at the first p < 0.05 raised false winners from
   4.7% to 32.3%, and replaced it with a corrected boundary (4.2%).
   -> 6 of 6

4. Worked on a cutting-edge RAG chatbot using LangChain and GPT.
   -> 1 of 6; missing: a number, a baseline (from X to Y, X vs Y), how it was measured, no vague verbs,
      no empty superlatives

5. Improved accuracy by 40%.
   -> 3 of 6; missing: a baseline (from X to Y, X vs Y), how it was measured, one or two lines (60-240
      characters)

6. Cut LLM costs by 60% and latency by 45% with caching, quantization and batching.
   -> 4 of 6; missing: a baseline (from X to Y, X vs Y), how it was measured

7. Responsible for leveraging state-of-the-art LLMs to revolutionize customer support across various
   teams.
   -> 1 of 6; missing: a number, a baseline (from X to Y, X vs Y), how it was measured, no vague verbs,
      no empty superlatives

8. Reduced latency.
   -> 2 of 6; missing: a number, a baseline (from X to Y, X vs Y), how it was measured, one or two lines
      (60-240 characters)
```

**Reading the results.**

- **The three bullets from measured work pass all six checks**, and each passes for the same reason: it
  says what changed, from what to what, and how the change was measured. Bullet 2 even says that the
  result is simulated from measured step times; a reader who learns that later, in an interview, would
  trust everything else less.
- **"Improved accuracy by 40%." passes 3 of 6.** It has a number and no vague words, but no baseline and
  no method, and it is too short to carry either. It invites the two questions a reviewer cannot ask a
  piece of paper: *40% of what?* and *measured how?*
- **"Cut LLM costs by 60% and latency by 45%…" passes 4 of 6.** It reads well and names real techniques,
  which is what makes it risky: the numbers have no conditions. Costs per what, at what quality, on what
  traffic? A version that would survive an interview: "from \$X to \$Y per 1,000 answered questions at
  equal accuracy on an N-item test set, by …".
- **"Worked on a cutting-edge RAG chatbot…" and "Responsible for leveraging state-of-the-art LLMs…" pass
  1 of 6.** "Worked on" and "responsible for" hide what you did; "cutting-edge" and "state-of-the-art"
  assert what the bullet should show. "Reduced latency." (2 of 6) is a claim with nothing attached.

> [!NOTE]
> The checker is a set of heuristics, not a judge. Its "baseline" check passes any sentence containing
> *from* ("loaded data from S3" would pass), and nothing in it can tell whether a number is true. The
> rule that matters most cannot be automated: **you must be able to reproduce every number on your
> resume, from your own repository, on request.** The deep-dive interview of §13.5 will test exactly
> that.

### Rules of honesty

Overstatement is the most common resume error, and the most expensive, because an interview is
designed to find it. These rules keep every claim defensible:

1. **Projects are projects.** List course and personal projects under "Projects", not under  "Experience",
   and never imply users, traffic or a production deployment you did not have. "Deployed to a local
   Kubernetes cluster" is a fine claim; "served production traffic" is not, unless it did.
2. **Say how a number was produced.** Public benchmark, your own labeled set, a simulation, a CPU run
   with a small model: the conditions belong in the bullet or, at the least, in the linked README.
3. **"We" is not "I".** In team work, describe your part. Interviewers ask "what did you do?" and the
   answer must match the bullet.
4. **Other people's results are not yours.** A paper's benchmark number reproduced on your machine is a
   reproduction; say so, which is itself a good bullet.
5. **List only tools you can be drilled on.** Every name in a skills list is an invitation to a  question.
   Ten tools you know beat thirty you have installed once.

### Structure and layout

The structure below is editorial advice, not a rule any reviewer enforces:

- **Headline (optional, two lines)**: the role you want and your strongest evidence, such as "Backend
  engineer moving into AI engineering; built an evaluated, permission-aware enterprise assistant (link)".
- **Experience**: your existing roles, with bullets rewritten to show the engineering that transfers.  If
  you built a Celery pipeline that processed documents, or added caching that cut a latency, write those
  bullets with their real numbers; they are as relevant to AI engineering as any model work.
- **Projects**: the capstone and two or three others, chosen for the role (see below), each with one or
  two bullets and a repository link.
- **Skills**, grouped so a reader can scan them: languages; LLM and retrieval; evaluation and MLOps;
  infrastructure. Only what you can discuss.
- **Education and certifications**, short.

For the file itself, use a single-column layout, standard section headings, and a PDF that contains
real text rather than an image of text. A simple test: copy all the text out of the PDF into a plain
text editor. If it comes out complete and in reading order, automated parsers are likely to read it
correctly too; if columns interleave or characters go missing, simplify the layout.

### Tailoring to the role

Job titles in this field are used inconsistently, so read the responsibilities in a posting rather
than its title. With that caveat, three emphases recur, and the table below, which is editorial
judgment, maps each to the projects and evidence worth featuring:

| Emphasis of the role | What the work centres on | Projects to feature | Evidence to put in bullets |
|---|---|---|---|
| Building applications around models (often titled GenAI or LLM application engineer) | RAG, agents, tool use, APIs, integration with existing systems | P1–P4, P7, P8 | Task success and answer quality with baselines; latency and cost at a stated load |
| Applied AI (often titled applied AI or AI product engineer) | Connecting model behavior to product outcomes; evaluation; experiments | P2, P6, P8, with the Chapter 12 work | Evaluation design, judges validated against people, A/B tests run correctly |
| Model-side work (often titled LLM or ML engineer) | Fine-tuning, inference optimization, serving | P5, P7, the Chapter 8 and §12.16 work | Quality before and after tuning, with intervals; throughput and memory measurements |

You do not need three resumes. Keep one master document with every bullet you can defend, and for each
application choose the projects and order the bullets so the most relevant evidence comes first.

### Project descriptions at three lengths

Every project in this course ends with a "resume-ready project description" (section 17 of each project
guide). Write it at three lengths, because you will need all three:

1. **One line**, for the resume: the bullet formula above.
2. **One paragraph**, 60–90 words, for the README's opening, a portfolio page or a professional  profile:
   the problem, what you built, the hardest part, the result with its baseline, and a link.
3. **Two minutes spoken**, for the start of a deep-dive interview (§13.5): context (about 15 seconds),
   the hard problem (30), what you built and the key decision (45), the result and what you would change
   (30).

A template for the capstone, with brackets where your own measured values go. The brackets are
deliberate: the only numbers that belong here are the ones your evaluation produced.

```text
One line
  Built a permission-aware assistant over [N] [policy documents] with hybrid retrieval, reranking and
  approval-gated tools; on [N] held-out questions it answered [X]% correctly (95% CI [a–b]) vs [Y]% for
  [baseline], with 0 cross-group leaks in [N] adversarial probes.

One paragraph
  [Users] need answers from documents they are allowed to read, with sources, and routine actions done
  for them. I built [name], an assistant that enforces access lists inside retrieval rather than in the
  prompt, cites every answer, and runs side-effecting tools only after approval. The hardest part was
  [the deep area]. On [N] held-out questions it reached [X]% (95% CI [a–b]) against [Y]% for [baseline];
  every change passes a paired release gate in CI. Code, evaluation report and design records: [link].
```

> [!IMPORTANT]
> **Interview focus:** treat every bullet as a question you will be asked: "Walk me through this
> one." For each, prepare the baseline, the method, the measurement conditions, one thing that went
> wrong on the way, and what you would do next. If you cannot, rewrite the bullet until you can.

> **Key takeaways**
> - A strong bullet has an action, a method, a result, a baseline and the conditions of the measurement.
> - The three bullets written from measured course results passed all six checks; "Improved accuracy by
>   40%." passed 3, and the vague drafts passed 1.
> - The checker finds missing parts, not false claims: honesty rules (projects are projects, "simulated"
>   stays simulated, "I" not "we") are yours to keep.
> - Write each project description at three lengths: one line, one paragraph, two minutes spoken.

---

## 13.5 Project Deep-Dive Interview Prep

> **In plain words.** In a project deep dive, the interviewer picks parts of your project and keeps asking
> "why?" and "how do you know?". Prepare a one-page dossier with your numbers and decisions, practise a
> two-minute and a ten-minute walkthrough, and rehearse chains of follow-up questions with evidence at
> every step.

### What a deep dive tests

Many interview loops for AI engineering roles include a conversation about a project you built: you
present it briefly, and the interviewer picks threads and follows them down. Formats vary between
companies and change over time, so take this description as editorial judgment rather than a promise
about any particular loop. What the conversation tests is stable, though, because it follows from the
format:

- **Ownership.** Did you build this, and which parts? Vague answers about your own code are the fastest
  way to lose an interviewer's trust.
- **Depth.** Do you know why it works, not only that it works? Can you explain the mechanism under a
  library call?
- **Judgment.** Which alternatives did you consider, and why did they lose? What would you do
  differently?
- **Evidence.** How do you know it works? What are the numbers, and how much can they be trusted?
- **Honesty about limits.** Where does it fail, and what does it not show?

A system design interview asks what you *would* build; a deep dive asks what you *did* build, and
every answer can be checked against it. That makes preparation unusually effective: the material is
your own, and you can rehearse it completely.

### The project dossier

Prepare one page per project you might present, and memorize the capstone's. It is the condensed
version of your README, ADRs and decision log:

```text
PROJECT DOSSIER — [name]

Problem and users      two lines: who needs what, and the constraint that makes it hard
Architecture           the diagram you can draw in 90 seconds (Figure 13.1, from memory)
Numbers sheet          8–10 numbers, each with its conditions:
                       evaluation set size and source; quality with 95% CI and the baseline;
                       latency p50/p95 at a stated load; cost per answered question;
                       corpus size; leak and attack test results
Five decisions         each: what you chose, the alternative that lost, and why (your ADRs)
Three failures         what went wrong, how you found it, what you changed, what it taught you
Next steps             what you would do with twice the time; what breaks at 100 times the traffic
Limits                 what the numbers do not show
```

The **numbers sheet** deserves the most care. In a deep dive, a number stated with its conditions
("66.0% on the 500 TREC test questions, 95% interval 61.7 to 70.0, with Qwen2.5-0.5B-Instruct on a
CPU", from Chapter 4) is worth more than any adjective, and a number you cannot explain is worse than
none. Every entry must come from a log or report in your repository.

### Two walkthroughs

Prepare two versions of the same story and rehearse them aloud, timed:

- **Two minutes**: the spoken description of §13.4 (context, the hard problem, what you built and the key
  decision, the result and what you would change). It opens the conversation and lets the interviewer
  choose where to go.
- **Ten minutes**: draw the architecture, follow one request through it (sign-in, retrieval with the
  access filter, the model call, a tool call with approval, the trace), then spend half the time on your
  deep area and its measurements, and close with limits and next steps.

Record yourself once. Most people discover that they spend too long on context and too little on the
decision and the evidence, and that they say "we" when they mean "I".

### The follow-up ladder

Interviewers rarely stay on the first question. They pick a thread and go down it: *what*, then *why
not the alternative*, then *how do you know*, then *is that number trustworthy*, then *what would you
change*. Prepare each important decision as a ladder of five steps, with evidence at every step.

```mermaid
flowchart LR
    L1["What does it do?"] --> L2["Why not the<br/>obvious alternative?"]
    L2 --> L3["How do you know<br/>it works?"]
    L3 --> L4["Can that number<br/>be trusted?"]
    L4 --> L5["What would you<br/>change, and when?"]
```
*Figure 13.4 — The follow-up ladder. Each step asks for evidence the previous answer did not give.*

Here is a complete ladder for one decision from this course, the release gate of Chapter 12, with
every answer taken from a measured result:

1. **"What does your release gate do?"** It blocks a change if the paired 95% interval of the overall
   difference reaches below −2 points, if any slice drops by 20 points or more with at least three items
   broken, or if a must-pass item fails (the ADR of §13.3).
2. **"Why not simply require a significant improvement?"** Because most real improvements would be
   blocked. With 500 items and these prompts, a true gain of 3 points is detected only 34% of the time by
   the paired test, and 6% of the time by an unpaired one (§12.3). The question a release must answer is
   "is it not worse by more than we can absorb?", which is a non-inferiority test with a margin.
3. **"How do you know the per-slice rule matters?"** It caught a change the overall test missed: the
   prompt that was best on the development split scored 0.626 on the test set, against 0.660 for the
   production prompt, a difference of −3.4 points with a 95% interval of −7.0 to +0.2 and McNemar p =
   0.079, so not significant overall; yet it broke 8 of the 9 abbreviation questions and fixed none
   (§12.9).
4. **"Nine items is tiny. Isn't that noise?"** By a significance test it is borderline: McNemar gives  p =
   0.013 on that slice, and 0.053 after the Holm correction for six slices. That is why the slice rule is
   an effect-size rule (20 points and at least three items broken), not a significance test, and the ADR
   records that choice. Its cost is more false alarms on small slices, which is worth paying when a missed
   regression would break a whole category of questions.
5. **"What would you change?"** Grow the small slices first, sized with the power calculation, because a
   9-item slice cannot support any rule well; and add a check that the gate's own thresholds still match
   the product's tolerance whenever the evaluation set changes.

Notice what makes this ladder work: each answer contains a number and its conditions, the weaknesses
are stated before the interviewer finds them, and the last step proposes something specific. The same
selection effect appears in step 3 as in Chapter 4: the prompt chosen because it was best on the
development split was worse on the test split, which is a story about overfitting to a development set
that you can tell from your own data.

> [!TIP]
> When you do not know an answer, say so, and then say how you would find out: "I didn't measure that.
> I'd expect X because Y, and I'd check it by Z." This is a strong answer, not a weak one. Guessing,
> and being caught, damages every other answer you gave.

### Representative questions

The questions below are representative of deep-dive conversations about an LLM system, written for this
course and not attributed to any company. For each, the right column lists what a strong answer
contains; use the list to check your own answers, not as a script.

| Area | Question | A strong answer contains |
|---|---|---|
| Scope | What did you decide not to build, and why? | Specific omissions tied to constraints; what would change the decision |
| Architecture | Walk me through one request from sign-in to the streamed answer. | The principal flowing through each layer; where it can fail; what is traced |
| Architecture | Why a workflow and not an agent (or the reverse)? | The task's structure; failure modes and cost of each; a measurement if you have one (§9.1) |
| Retrieval | How did you choose the chunk size and the retriever? | An ablation with intervals on your data, not a default; what it cost |
| Retrieval | What happens when the answer is not in the documents? | Abstention behavior, how it was measured, and its false-abstention rate |
| Evaluation | Where did your evaluation set come from, and how big is it? | Source, labeling rules, the split, the size from a power calculation, contamination checks |
| Evaluation | You use an LLM judge. Why should I trust it? | Agreement with human labels on your data; the biases tested and reduced (§12.5) |
| Evaluation | How do you stop a prompt change from shipping a regression? | Paired comparison, a margin, slices, must-pass items, run-to-run noise (§12.9) |
| Security | How do you know a user cannot see another group's documents? | Enforcement in retrieval and tools; the automated leak tests; what is not covered |
| Security | How does the system handle injected instructions in a retrieved document? | Untrusted-input handling, tool permissions, approval, the measured attack set (§11.16) |
| Reliability | What happens when the model provider times out? | Timeouts, retries with budgets, the fallback, the user's experience, the trace |
| Cost and latency | What does one answer cost, and where does the time go? | Token usage per step from traces; p50/p95 at a stated load; the largest lever (§11.17) |
| Operations | How would you know the system got worse last Tuesday? | Online signals: sampled traces graded offline, feedback rates, drift, alerts (§12.17) |
| Process | What went wrong during the build? | A real failure, how it was found, the fix, the test that now prevents it |
| Reflection | What would you do differently if you started again? | A specific change with a reason, not "more tests" |
| Scale | What breaks first at a hundred times the traffic? | A component, a number (a limit or a measured capacity), and the fix |

### Stories for behavioral questions

Behavioral questions ("tell me about a time when…") are often answered with the **STAR** structure:
the Situation, your Task, the Actions you took, and the Result. The capstone gives you good material if
you collect it while you build. Prepare three stories:

1. **A hard bug**: how it showed itself, how you narrowed it down, the cause, the fix, and the test that
   now guards against it.
2. **A decision you reversed**: what you believed, what evidence changed your mind, and what you did
   about the work already done. (Your ADRs record the before and after.)
3. **A trade-off under time pressure**: what you cut, why, and what it cost.

Each story ends with a result, and the best results are measured: "the leak test caught it on the next
merge" is better than "it worked".

### A practice plan

Week 26 of the roadmap is for interview preparation. A plan that fits it:

- Write the dossier for the capstone and for one other project.
- Rehearse both walkthroughs aloud until the two-minute version takes two minutes.
- Run three mock deep dives with a peer, swapping roles. The interviewer picks threads from the
  representative questions and climbs the ladder; afterwards, check every claim you made against your
  numbers sheet, and count how often you said "we" for work you did alone.
- Drill the wider question bank and the system design exercises in [Interview
  Preparation](Interview_Preparation/README.md).

> **Key takeaways**
> - A deep dive tests ownership, depth, judgment, evidence and honesty about limits.
> - The numbers sheet is the core of the dossier: every number with its conditions, every one from your
>   own logs.
> - Prepare each key decision as a five-step ladder: what, why not the alternative, how do you know, can
>   it be trusted, what would you change.
> - "I didn't measure that; here is how I would" is a strong answer; a guess that is caught is not.

---

## 13.6 Staying Current

> **In plain words.** New models, tools and papers arrive every week, and you cannot read them all.
> Instead, check each one against a simple question: does it change a decision in my system? If it does,
> measure it on your own evaluation set, decide, and write the decision down.

### Too much news, too few decisions

Every week brings new models, library releases, papers and leaderboard changes. Reading all of it is
impossible, and most of it would not change anything you do. The goal of staying current is not to know
everything; it is to **notice the changes that affect decisions in your own systems, and to test those
changes cheaply**. Engineers who do this well read less than you might expect, and measure more.

This chapter's course material has a shelf life too. Model IDs, library versions and prices were
checked while it was written, and some will have changed by the time you read them. The methods will
not: measuring with intervals, comparing paired results, gating releases, enforcing permissions
outside the model. When a listing breaks because a library changed, the routine below (read the
changelog, pin, fix, re-run the evaluation) is exactly the skill being practised.

### Triage: three questions

Run anything new through three questions before you spend time on it:

1. **Does it change a decision I have made?** A new model may change your model choice; a new retrieval
   method may change your pipeline; a deprecation may force a migration. If it changes nothing, note it
   and move on.
2. **Can I measure it on my own evaluation set?** If your Chapter 12 harness can test it in an hour, test
   it. A claim measured on your data outweighs any number of claims measured on someone else's.
3. **What would adopting it cost?** Migration work, new failure modes, lock-in, price. A 2-point gain that
   doubles the cost per answer may not be worth having.

```mermaid
flowchart LR
    S["Scan<br/>sources"] --> T{"Changes a<br/>decision?"}
    T -- no --> N["Note it"]
    T -- yes --> M["Measure on<br/>your evaluation"]
    M --> D["Adopt, trial<br/>or hold"]
    D --> R["Record it<br/>(decision log, ADR)"]
    R --> S
    N --> S
```
*Figure 13.5 — Staying current as a loop that ends in recorded decisions, not in a longer reading
list.*

### Sources, by what they are good for

| Kind | Examples | Read it for | How often |
|---|---|---|---|
| Changelogs and deprecations of what you depend on | Claude Platform release notes and model deprecations; the OpenAI API changelog; the GitHub releases of your libraries (for example vLLM, Transformers) | Breaking changes, new features you can use, retirement dates | Weekly |
| Primary research | The arXiv listing for computation and language (`cs.CL`); Hugging Face Daily Papers | New methods; the few papers that bear on your system | Weekly, skimming titles |
| Public evaluations | Arena (formerly LMArena) and benchmark leaderboards | A shortlist of models to evaluate yourself | When you are choosing |
| Engineering write-ups | Engineering blogs of teams that run large systems, such as Anthropic's; library documentation | How others solved problems you have | When a problem calls for it |

Notes on using them well:

- **Deprecations are not optional reading.** Hosted models are retired on a schedule. Anthropic's
  deprecations page states that requests to retired models fail, and that publicly released models get at
  least 60 days' notice before retirement. Subscribe to the pages for every provider you use, and keep the
  model ID in configuration (§12.1) so that a migration is a configuration change followed by an
  evaluation run.
- **Leaderboards rank someone else's task.** Arena's rankings come from users voting between the answers
  of two anonymous models; that measures the preferences of its users on their prompts, which may or may
  not resemble yours, and static benchmarks can be contaminated (§12.3). Use public rankings to choose
  what to evaluate, and your own evaluation to choose what to ship.
- **Volume is the enemy of reading.** The daily arXiv listing in computation and language is far longer
  than anyone can read. Skim titles, read abstracts of the few that touch a decision of yours, and read in
  full only the ones you might act on.

### Reading a paper as an engineer

When a paper might change what you build, read it with the questions this course trained you to ask:

- **What is the baseline?** A gain over a weak baseline says little. Is the baseline tuned as carefully as
  the proposed method?
- **How large is the evaluation, and are there error bars?** A 1-point gain on 500 items is inside the
  noise of a single comparison (§12.3); several such gains reported without intervals deserve doubt.
- **Could the test data have been seen in training?** Public benchmarks leak into web-scale training data
  (§12.3).
- **Does it hold at your scale, on your hardware, at your latency and cost?** A method that needs a large
  GPU cluster or ten model calls per answer may be irrelevant to your system, however good it is.
- **What does it cost?** Extra tokens, extra calls, extra infrastructure; compare at equal cost where you
  can.

### Reproduce one claim a month

The best way to keep your skills current is to reproduce, at small scale, a claim that matters to your
work: a retrieval trick, a prompting method, a quantization result, a judge's agreement with people.
Run it on the CPU with the course's methods (paired comparisons, intervals, contamination checks), and
write up what you found, including when the effect disappears. You have done this already: Chapter 4
showed that the best of ten prompts on the development set (63.3%) scored 62.6% on the test set, below
the median candidate's 66.0%, a small reproduction of the winner's curse. A reproduction that confirms a
claim is useful; one that finds the limits of a claim is more useful, and makes an excellent portfolio
piece and interview story.

### A weekly routine

The routine below is a suggestion, sized to survive a busy week:

| Time | Activity | Output |
|---|---|---|
| 30 minutes | Changelogs and deprecations for your stack | Upgrade or migration tasks, with dates |
| 30 minutes | Skim paper listings and engineering posts; pick at most two to read | Notes on anything that changes a decision |
| 30 minutes | Run one small measurement, or update the decision log | A result or a recorded decision |
| Quarterly, 2–3 hours | Re-run the capstone evaluation with the newest models you could switch to | A table of quality, latency and cost; a decision to switch or stay |

The quarterly re-run is the most valuable line. Your evaluation harness turns a model upgrade from a
gamble into a measured change, and the table it produces is also a record, for interviews, of how your
system's options have changed over time.

### Contribute and write

Two habits compound over a career and make your work visible:

- **Contribute to the tools you use.** Bug reports with minimal reproductions, documentation fixes, small,
  well-tested features. Read the project's contribution guide first and respect the maintainers' time; a
  clear issue with a reproduction is a contribution in itself.
- **Write up your measurements.** One post per project or reproduction, with the numbers and their
  conditions. Writing forces you to understand what you measured, and a public record of careful
  measurement is the most convincing portfolio there is.

> [!IMPORTANT]
> **Interview focus:** "How do you keep up with the field?" Avoid a list of newsletters. Describe your
> routine, then give one concrete example of a change you evaluated: what it was, how you measured it
> on your own data, what you decided, and why.

> **Key takeaways**
> - Triage with three questions: does it change a decision, can I measure it on my data, what would
>   adopting it cost.
> - Read changelogs and deprecation pages for everything you depend on; requests to retired models fail.
> - Public leaderboards measure someone else's task: use them to choose what to evaluate, not what to
>   ship.
> - Re-run the capstone evaluation against new models each quarter, and reproduce one claim a month.

---

## Revision Sheet

**The mental model.** A reviewer, a resume reader and an interviewer all ask the same thing: *how do
you know?* Build the capstone so that every important property has evidence (a test, a log, a report
with intervals), then present the evidence where it is found in seconds: the README's first screen,
the resume bullet's numbers, the first two minutes of the deep dive.

**Decision rules.**

| If… | Then… | See |
|---|---|---|
| You must enforce who sees what | Filter in the retrieval query and check in every tool, using the principal; never in the prompt | §13.1 |
| You are planning the build | Vertical slices; a deployed, measured system after every milestone | §13.2 |
| Time runs short | Cut features, never the evaluation gate, the permission tests or the README | §13.2 |
| You report a result | Baseline, interval and conditions in the same table, linked to the report | §13.3 |
| A secret reached a remote repository | Revoke or rotate it first; rewriting history is not enough | §13.3 |
| A file is generated (index, weights) | Do not commit it; commit the script and pin the data | §13.3 |
| A bullet has a number | Write both ends (from X to Y) and how it was measured | §13.4 |
| You do not know an answer | Say so, give your expectation and how you would check it | §13.5 |
| Something new appears | Ask whether it changes a decision; if so, measure it on your own evaluation | §13.6 |

**Numbers worth remembering.**

- The audit of §13.3: the CI demonstration passed 7 of 15 checks (seven of its eight failures were the
  missing README), the weekend project 1 of 15, and the same code with documentation 15 of 15.
- The evaluation report: overall −3.4 points, 95% CI −7.0 to +0.2, McNemar p = 0.079 (not
  significant), yet 8 of 9 abbreviation answers broken and none fixed.
- Power with 500 items: a true gain of 3 points is detected 34% of the time by the paired test and 6%
  by an unpaired one.
- GitHub warns above 50 MiB per file and blocks above 100 MiB; you can pin up to six repositories and
  gists.
- Anthropic gives at least 60 days' notice before retiring a publicly released model; requests to a
  retired model fail.

**Top mistakes.**

1. Building in layers and integrating in the last week.
2. Writing the evaluation set after tuning, so it measures what was tuned.
3. Putting permissions in the prompt.
4. Results without a baseline or an interval; claims ("fast", "accurate") without numbers.
5. Committed secrets, `.env` files and generated artifacts.
6. Resume numbers you cannot reproduce from your own repository.

**Test yourself.**

1. Why is filtering documents after retrieval weaker than filtering in the query? (§13.1)
2. Why does the evaluation gate (M2) come before security and hardening? (§13.2)
3. A repository has tests, CI and a lock file but fails 7 of 15 audit checks. What is missing, and how
   long does it take to fix? (§13.3)
4. Rewrite "Improved accuracy by 40%." so that it would survive an interview. What do you need to know
   first? (§13.4)
5. Climb the follow-up ladder for one decision in your own capstone, with a number at every step.
   (§13.5)

---

## References and Further Reading

**Capstone data**
- Yu et al., *Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing
  and Text-to-SQL Task* (EMNLP 2018): https://arxiv.org/abs/1809.08887 · dataset and licence (CC BY-SA
  4.0): https://yale-lily.github.io/spider
- BIRD, a larger text-to-SQL benchmark (12,751 question-SQL pairs over 95 databases; CC BY-SA 4.0):
  https://bird-bench.github.io/
- The Chinook sample database (MIT licence): https://github.com/lerocha/chinook-database
- GOV.UK terms and conditions, for the Open Government Licence v3.0 that covers most of its content:
  https://www.gov.uk/help/terms-conditions

**Documenting a project**
- Nygard, *Documenting Architecture Decisions* (2011):
  https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions
- Mitchell et al., *Model Cards for Model Reporting* (FAT* 2019): https://arxiv.org/abs/1810.03993
- Gebru et al., *Datasheets for Datasets* (2018; CACM 2021): https://arxiv.org/abs/1803.09010
- GitHub Docs, *Managing your profile README*:
  https://docs.github.com/en/account-and-profile/setting-up-and-managing-your-github-profile/customizing-your-profile/managing-your-profile-readme
- GitHub Docs, *Pinning items to your profile*:
  https://docs.github.com/en/account-and-profile/setting-up-and-managing-your-github-profile/customizing-your-profile/pinning-items-to-your-profile

**Repository hygiene**
- GitHub Docs, *About large files on GitHub*:
  https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github
- GitHub Docs, *About push protection*:
  https://docs.github.com/en/code-security/secret-scanning/introduction/about-push-protection
- GitHub Docs, *Removing sensitive data from a repository*:
  https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository
- pre-commit, a framework for multi-language Git hooks: https://pre-commit.com/
- Gitleaks, a secret scanner for Git repositories: https://github.com/gitleaks/gitleaks
- Hugging Face, *Spaces overview* (hardware and lifecycle of hosted demos):
  https://huggingface.co/docs/hub/spaces-overview

**Staying current**
- Claude Platform release notes: https://platform.claude.com/docs/en/release-notes/overview
- Claude model deprecations: https://platform.claude.com/docs/en/about-claude/model-deprecations
- OpenAI API changelog: https://developers.openai.com/api/docs/changelog
- vLLM releases: https://github.com/vllm-project/vllm/releases
- Hugging Face Transformers releases: https://github.com/huggingface/transformers/releases
- arXiv, recent submissions in Computation and Language: https://arxiv.org/list/cs.CL/recent
- Hugging Face Daily Papers: https://huggingface.co/papers
- Arena, how the rankings are produced: https://arena.ai/how-it-works
- Anthropic Engineering blog: https://www.anthropic.com/engineering
