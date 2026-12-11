# Chapter 12 — LLMOps, Evaluation & Deployment

> **Level 12 of 12** · Estimated time: 3 weeks (24–30 hours, plus about two and a half hours of experiment
> runtime on a laptop CPU) · Prerequisites: Chapter 1 (Lab 1.4, the evaluation-statistics helper), Chapter
> 4 (§4.9 prompt optimization, §4.10 prompt evaluation), Chapter 6 (§6.14 evaluating a RAG system),
> Chapter 8 (§8.12 evaluating fine-tuned models), Chapter 11 (the `svc` service, §11.18 observability)
> **What you will build:**
> - contamination checks that find test questions already present in the training data, and a power
>   calculation that says how many evaluation items a release decision needs;
> - an audit of LLM judges against 3,355 human judgments: agreement, position bias and length bias;
> - hallucination detectors scored against expert span labels on RAGTruth, and RAGAS faithfulness with a
>   small local judge;
> - a regression suite with release policies, per-slice checks and a measurement of run-to-run noise;
> - experiment tracking and a prompt registry in MLflow, with promotion by evaluation;
> - a CI pipeline: fast tests, an evaluation gate, and a workflow that keeps secrets away from forks;
> - a Dockerfile and Kubernetes manifests for the Chapter 11 service and a GPU model server, with the lock
>   file and pinned base images checked against their registries and the manifests validated against the
>   Kubernetes 1.37 schemas;
> - the same Claude request through the Claude API, Amazon Bedrock, Microsoft Foundry and Vertex AI;
> - a roofline estimate of decode speed, checked against a measurement;
> - a drift monitor on embeddings, and a simulation of what peeking does to an online A/B test.

---

## Chapter at a Glance

Everything before this chapter built something: prompts, retrieval, fine-tuned models, agents, a
service. This chapter asks two questions about all of it. **Is it good?** And **does it stay good** after
the next prompt edit, model upgrade, index rebuild or dependency bump? LLMOps is the discipline that
answers both, continuously, and ships changes only when the answers are yes.

Machine-learning operations already had most of the vocabulary: datasets, metrics, registries,
pipelines, monitoring. Language-model applications change the details in ways that matter:

- **Outputs are open-ended.** Most answers have no single correct string, so much of the grading is done
  by models (§12.5), and the graders need evaluating too.
- **The system changes without you.** A hosted model can be updated or retired under the same name, and
  every prompt edit is a new model. Evaluation is not a phase before launch; it runs on every change
  (§12.9, §12.11).
- **Failures are fluent.** A hallucinated answer reads as well as a correct one (§12.8), so a wrong answer
  rarely looks like an error in a log.
- **Evaluation sets are small and leaky.** Hundreds of items, not millions, often written by the same
  people and models that built the system, so sample size (§12.3) and contamination (§12.3) decide what a
  score can prove.
- **Deployment spans two kinds of infrastructure.** A stateless service that scales on CPU (§12.12,
  §12.13), and model inference that is either an API with quotas (§12.14, §12.15) or GPUs you run yourself
  (§12.16).

**The experimental setup.** The evaluation experiments use public data with human labels, so that every
metric can be checked against people: the TREC question-classification results of Chapter 4 (two
prompts, 500 test questions, per-question correctness); 3,355 expert human judgments of chatbot answers
from MT-Bench (Zheng et al., 2023); and the 2,700 test answers of RAGTruth (Niu et al., 2024), model
answers whose hallucinated spans were marked by annotators. Where a model must judge or generate, it is
the
Qwen2.5-0.5B-Instruct of earlier chapters on a CPU, so absolute scores are those of a very small model;
the methods are the point, and the chapter says where a larger judge would change a conclusion.
Deployment artifacts are validated without a Docker engine, a cluster or a cloud account: manifests
against the official schemas, workflows with two linters, the Dockerfile's lock file and base images
against their registries, cloud clients against a mock transport that records every request.
Beyond the course environment (see the README), the chapter needs these packages:

```bash
uv pip install deepeval ragas mlflow "anthropic[bedrock,vertex]" azure-identity boto3 instructor
```

Our runs used DeepEval 4.3.7, RAGAS 0.4.4, MLflow 3.18.1, the Anthropic SDK 2.17, scikit-learn 1.9,
datasets 5.0, transformers 5.26 and PyTorch 2.15 (CPU), plus three command-line tools installed with
pip into a separate environment: actionlint 1.7.12 (via `actionlint-py`), check-jsonschema 0.40.0 and
uv 0.13.13.

**Learning objectives.** By the end of this chapter you will be able to:

1. Describe the LLMOps lifecycle, the artifacts it versions, and the changes that must trigger an
   evaluation.
2. Build a golden dataset with slices, labeling rules and contamination checks, and compute how many items
   a decision needs.
3. Choose metrics for a task, and know which ones agree with human judgment.
4. Use LLM judges, measure their agreement with people and their biases, and reduce the biases.
5. Measure faithfulness and detect hallucinations with RAGAS, DeepEval, NLI models and trained detectors,
   and report how well each detector works.
6. Gate releases with regression tests that use paired statistics, non-inferiority margins and slices, and
   account for run-to-run noise.
7. Version prompts, models, data and evaluations, and track experiments so that any result can be
   reproduced.
8. Build a CI/CD pipeline for an LLM application that is fast, cheap and safe with secrets.
9. Package and deploy an LLM service and a self-hosted model with Docker and Kubernetes, on AWS or Azure,
   and choose between GPU and CPU inference from first principles.
10. Monitor a live system: sample traces for review, detect drift, run A/B tests correctly, and roll back.

### Priority map

| Topic | Priority | Interview relevance |
|-------|----------|---------------------|
| The LLMOps lifecycle; what to version | **CORE** | High |
| Offline vs online evaluation; staged releases | **CORE** | High |
| Golden datasets, contamination, sample size | **CORE** | High |
| Metrics and their agreement with people | **CORE** | High |
| LLM-as-a-judge and its biases | **CORE** | High |
| RAGAS | **ADVANCED** | Medium |
| DeepEval and evaluations as tests | **ADVANCED** | Medium |
| Hallucination detection | **CORE** | High |
| Regression testing and release gates | **CORE** | High |
| Versioning, experiment tracking, registries | **ADVANCED** | Medium |
| CI/CD for LLM applications | **CORE** | High |
| Docker for LLM services | **ADVANCED** | Medium |
| Kubernetes for services and GPU inference | **ADVANCED** | High |
| AWS deployment (Bedrock, ECS, EKS, SageMaker AI) | **ADVANCED** | Medium |
| Azure deployment (Foundry, Container Apps, AKS) | **ADVANCED** | Medium |
| GPU vs CPU inference | **CORE** | High |
| Online evaluation, monitoring and A/B tests | **CORE** | High |

### How the chapter fits the course

Earlier chapters left promises for this one, and it keeps them: the contamination check that a loss
"too good to be true" called for (Chapter 2, §12.3); judges validated against human labels (Chapters 4
and 6, §12.5); faithfulness and hallucination metrics for RAG (Chapter 6, §12.6–12.8); paired regression
gates in CI, extended from `prompt_eval.py` (Chapter 4, §12.9 and §12.11); a registry for the adapters,
manifests and model cards of Chapter 8 (§12.10), and a release gate run on the served, quantized model
(§12.9); online sampling of agent traces (Chapter 9) and the traces of Chapter 11 turned into online
evaluation (§12.17); and the Chapter 11 service in a container on Kubernetes (§12.12, §12.13). Chapter 13
then uses all of it in a capstone project.

---

## How to Study This Chapter

**The big picture.** Everything you built in earlier chapters produces answers. This chapter is about
two questions: **are the answers good enough to ship, and do they stay good?** The first half builds the
measuring instruments: evaluation sets, metrics, judges, hallucination detectors and release gates, each
checked against human labels. The second half builds the machinery that runs those instruments on every
change and carries a passing change safely into production: tracking, CI/CD, containers, Kubernetes,
the clouds, hardware, and monitoring after launch.

| Part | Sections | The question it answers |
|---|---|---|
| The lifecycle | §12.1–12.2 | What changes, what must be versioned, and how does a change reach users safely? |
| Measuring quality | §12.3–12.5 | What do we test on, how many items do we need, which metrics and judges can we trust? |
| Tools and detectors | §12.6–12.8 | What do RAGAS, DeepEval and hallucination detectors measure, and how well? |
| Deciding | §12.9–12.10 | When is a change allowed to ship, and how do we keep a record of why? |
| Shipping | §12.11–12.15 | How do CI/CD, containers, Kubernetes, AWS and Azure carry a change to production? |
| Running | §12.16–12.18 | Which hardware, how to watch the live system, and how it all fits together |

**A reading path in three passes.**

| Pass | Read closely | Skim | Goal | Time |
|---|---|---|---|---|
| 1 — Measure and decide | §12.1, 12.2, 12.3, 12.4, 12.5, 12.9 | The statistics' derivations | Build an evaluation set and a release gate you can defend | 9–11 h |
| 2 — Tools and detectors | §12.6, 12.7, 12.8, 12.10, 12.17 | Library-specific APIs | Use frameworks and detectors critically; track runs; monitor online | 7–9 h |
| 3 — Ship it | §12.11–12.16, 12.18 | Cloud services you do not use | Take a change from pull request to production | 8–10 h |

For interviews, the most asked topics are §12.3 (how many evaluation items, and contamination), §12.5
(judges and their biases), §12.8 (hallucination detection), §12.9 (release gates), §12.11 (CI for LLM
applications), §12.13 (Kubernetes for model serving), §12.16 (why decoding is memory-bound) and §12.17
(online evaluation and A/B tests).

**About the experiments.** Most experiments reuse fixed, public, human-labeled data, so they run in
seconds and repeat exactly: the per-question TREC results of Chapter 4, MT-Bench human judgments and
RAGTruth. The ones that call a model use Qwen2.5-0.5B on the CPU; RAGAS needs the local OpenAI-compatible
server of Chapter 7 on port 8001. The deployment listings (`ci_demo.sh`, `lint_mistakes.sh`,
`docker_check.sh`, `k8s_check.sh`, `cloud_clients.py`) need no cluster, Docker engine or cloud account.
Run `regression_suite.py`, `sample_size.py` and `ab_peeking.py` first: they take seconds and carry the
chapter's statistical ideas.

**Jargon buster.**

| Term | Plain meaning |
|---|---|
| Golden set | A versioned, labeled set of test items that every change is evaluated on |
| Slice | A subset of items that share a property (a topic, a language, a customer) |
| Contamination | Test items, or near copies, that the system saw during training or prompting |
| Paired test | A comparison of two versions on the same items, item by item |
| Power | The probability that a test detects a real difference of a given size |
| Non-inferiority | "Not worse by more than a margin fixed in advance" |
| LLM-as-a-judge | A model that grades outputs, pointwise or by comparing two answers |
| Position / length bias | A judge's preference for the first (or second) answer / for the longer one |
| Faithfulness | Support of an answer by the sources it was given |
| NLI | Natural language inference: does one text entail, contradict or not address another? |
| Regression | An item, slice or metric that got worse after a change |
| Must-pass item | A test case whose failure blocks a release by itself |
| Prompt registry, alias | Numbered prompt versions / a movable name such as `production` |
| Digest | The content hash that identifies a container image exactly |
| Required check | A CI result that branch protection requires before merging |
| OIDC | Short-lived cloud credentials for CI jobs, instead of stored keys |
| Probe (startup, liveness, readiness) | Kubernetes' checks for "started", "alive" and "ready for traffic" |
| Inference profile | Bedrock runtime's model ID with a geography prefix, such as `global.` |
| Deployment name | What Foundry and Azure OpenAI expect in the `model` field |
| Roofline, ridge point | A performance model; the operations-per-byte at which compute and bandwidth limits meet |
| Prefill, decode | Processing the prompt / generating one token per step |
| Drift | A change in production inputs relative to the evaluation data |
| Peeking | Checking an A/B test repeatedly and stopping at the first significant result |

---

## 12.1 The LLMOps Lifecycle

> **In plain words.** LLMOps is the discipline of shipping changes to an LLM application without breaking
> it. What changes is usually not a model file but a configuration: a prompt, a model ID, retrieval
> settings, tools or code. This section draws the loop that every change goes around, lists what must be
> versioned, and says which changes must trigger an evaluation.

An LLM application is never finished. The prompt is edited, documents are added to the index, the
provider ships a new model, a library changes a default, users start asking a kind of question nobody
anticipated. Each of these changes the behavior of the system, and most of them do so without any
change to your code. **LLMOps** is the set of practices that keeps such a system good through all of
these changes: define what good means, measure it before every release, ship in stages, watch it in
production, and feed what you learn back into the measurements.

### What carries over from MLOps, and what does not

| Concern | Classical MLOps | LLM applications |
|---|---|---|
| What changes most often | Training data and model weights | Prompts, retrieval data, tools, provider models |
| Who trains the model | You | Usually a provider; you fine-tune sometimes (Chapter 8) |
| Ground truth | Labels for each example | Often absent: open-ended answers, graded by rubric or judge |
| Grader | A metric function | Code checks, LLM judges, people; the judges need validation |
| Evaluation set | Thousands to millions of labeled rows | Hundreds of curated cases, with slices |
| Typical failure | Accuracy drifts down | Confident, fluent, wrong answers; unsafe or off-policy output |
| Cost of evaluation | Cheap inference | Model calls for every item, sometimes a judge call too |
| Release unit | A model artifact | A configuration: prompt + model + retrieval + tools + code |

The last row is the important one. In an LLM application the thing you release is not a single model
file. It is a **configuration**: the prompt templates, the model identifier and decoding settings, the
retrieval index and how it was built, the tool definitions, the guardrails and the code that ties them
together. Change any part and you have a different system, which must earn its release the same way.

### The lifecycle

```mermaid
flowchart TB
    D["1. Define<br/>task, users, risks,<br/>success criteria"] --> G["2. Data<br/>golden set, slices,<br/>traces from production"]
    G --> B["3. Build<br/>prompt, retrieval,<br/>tools, fine-tune"]
    B --> E["4. Evaluate offline<br/>metrics, judges,<br/>safety, cost"]
    E --> R{"5. Release gate<br/>better, or not worse,<br/>on every slice?"}
    R -- "no" --> B
    R -- "yes" --> S["6. Deploy in stages<br/>shadow, canary,<br/>A/B test"]
    S --> M["7. Monitor online<br/>feedback, drift,<br/>sampled review"]
    M --> L["8. Learn<br/>failures become<br/>new test cases"]
    L --> G
```

*Figure 12.1 — The LLMOps lifecycle. Every change goes around the loop; production failures come back as
test cases.*

1. **Define.** Write down who the users are, what the system must do, what it must never do, and how
   success will be measured, before building anything. A vague goal ("helpful answers") produces an
   evaluation that cannot fail.
2. **Data.** Build a golden dataset (§12.3) from real inputs, with slices for the cases that matter, and
   keep adding to it.
3. **Build.** Prompts (Chapter 4), retrieval (Chapter 6), tools and agents (Chapter 9), fine-tuning
   (Chapter 8): whatever the task needs, smallest change first.
4. **Evaluate offline.** Score the candidate on the golden set with metrics (§12.4), judges (§12.5),
   faithfulness and hallucination checks (§12.6–12.8), plus latency and cost.
5. **Release gate.** Compare the candidate with what is in production, on the same items, with paired
   statistics and per-slice checks (§12.9), automatically in CI (§12.11).
6. **Deploy in stages.** Shadow traffic, then a small canary, then an A/B test or a gradual rollout
   (§12.2, §12.17), with a one-step rollback.
7. **Monitor online.** Feedback, drift, sampled human review, cost and latency (§12.17).
8. **Learn.** Every diagnosed production failure becomes a new test case, so the same mistake cannot ship
   twice.

The loop is the same whether the change is a one-word prompt edit or a new fine-tuned model; only the
size of the evaluation and the length of the rollout change.

### What to version

A result you cannot reproduce is an anecdote. Reproducing one means knowing every input that shaped it:

| Artifact | What to record | Why |
|---|---|---|
| Prompt templates | Template text, version, variables (§4.7, §12.10) | A one-word edit changes behavior |
| Model | Provider and exact model ID, or weights and revision for open models | Names can point to new snapshots |
| Decoding | `max_tokens`, effort or thinking settings, sampling values where allowed, stop sequences | Changes length, cost and accuracy |
| Retrieval | Corpus snapshot, chunking settings, embedding model, index build ID (Chapter 6) | A rebuilt index is a new system |
| Tools | Names, descriptions, schemas, permissions (Chapter 9) | Tool descriptions are prompts |
| Guardrails | Input and output filters, their thresholds and versions (§11.16) | They change what users see |
| Fine-tuned weights | Base model, adapter, data hash, `manifest.json`, model card (Chapter 8) | Training is not repeatable without them |
| Code and dependencies | Commit, lockfile, container image digest (§12.12) | Library defaults change between versions |
| Evaluation set | Version or content hash, and its slices | Scores on different sets are not comparable |
| Judge | Judge model ID, judge prompt, rubric version (§12.5) | A new judge is a new ruler |

The last two rows are easy to forget. A score is a measurement made with an evaluation set and a judge;
change either and last month's numbers stop being comparable with today's. Treat them as versioned
dependencies of every score you report.

### What triggers an evaluation

| Change | What can break | Minimum evaluation before release |
|---|---|---|
| Prompt edit | Anything the prompt governs; formats; refusals | Full golden set, paired against production (§12.9) |
| New model or model version | Everything, often in surprising slices | Full golden set, safety set, cost and latency; shadow traffic |
| Provider retires a model | The same as a new model, on the provider's schedule | Start early: retirement dates are published in advance |
| Retrieval change (chunking, embeddings, corpus) | Recall, faithfulness, citations | Retrieval metrics and faithfulness (§12.6, Chapter 6) |
| Fine-tuned model (Chapter 8) | Target task, general skills, safety | Target set, a general-skills set, safety evaluations, on the served (quantized) artifact |
| Framework or SDK upgrade (Chapter 7) | Defaults: retries, timeouts, prompt formatting | Golden set and the fast test suite |
| Tool or schema change | Tool selection, argument errors | Agent tasks (§9.14) |
| Guardrail threshold change | False refusals, leaks | Safety set and a benign set, both |

Two rows deserve a comment. A fine-tuned model must be evaluated in the form it will be served: a
quantized model (§8.14) is a different model from the one you trained, and the gate must run on it.
And a provider model change is not optional: hosted models are deprecated and retired on published
schedules, so every application on a hosted model will go through a model migration, ideally with an
evaluation suite that is already in place.

### Cadence

Not every check runs on every change. A practical split:

| When | What runs | Cost |
|---|---|---|
| Every commit | Unit tests with fake models (§11.2), schema checks, linting | Seconds, no API calls |
| Every change to prompts, models, retrieval or tools | Golden-set evaluation and the release gate (§12.9, §12.11) | Minutes, a few dollars |
| Nightly | Full evaluation including judged metrics, safety and robustness sets | An hour, tens of dollars |
| Before a release | All of the above, plus shadow or canary traffic | Hours to days |
| Continuously | Online metrics, sampled human review, drift, canary queries (§12.17) | Ongoing |

> [!WARNING]
> **Common mistakes**
> - **Evaluating once, at launch.** The system keeps changing after launch; so must the evaluation.
> - **Versioning code but not prompts, indexes or judges.** The behavior lives in all of them.
> - **Pointing production at a moving model name.** A silent upgrade is an unevaluated release.
> - **Treating the evaluation set as fixed.** It should grow with every diagnosed failure, and be
>   versioned so that old and new scores are not compared by accident.

> [!IMPORTANT]
> **Interview focus:** "How is LLMOps different from MLOps?" The release unit is a configuration
> (prompt, model, retrieval, tools, code), not a model file; much of the grading is done by models that
> need validating; the model can change underneath you; evaluation sets are small and curated, so
> statistics matter; and the loop closes by turning production failures into test cases.

> **Key takeaways**
> - The release unit is a configuration (prompt, model, retrieval, tools, code), and every part of it can
>   change behavior.
> - Much of the grading is done by models, and those graders need evaluating too.
> - A hosted model can change under the same name, so pin model IDs and re-evaluate on schedule.
> - Every production failure should come back as a test case; that loop is what makes each release safer.

---

## 12.2 Offline vs Online Evaluation

> **In plain words.** Offline evaluation tests a version on questions you chose; online evaluation watches
> it on the questions users actually ask. Neither is enough alone. A change should pass offline first,
> then meet real traffic in steps (shadow, canary, A/B test), each with a way back.

**Offline evaluation** runs the system on a fixed, labeled dataset before release. **Online evaluation**
measures the system on live traffic after (or during) release. They answer different questions, and a
mature team needs both:

| | Offline | Online |
|---|---|---|
| Question it answers | Is the candidate at least as good as production, on known cases? | Does it work for real users, on today's inputs? |
| Inputs | A curated golden set (§12.3) | Live requests, whatever users send |
| Labels | Reference answers, rubrics, judges, annotators | Feedback, outcomes, sampled human review, judges |
| Speed | Minutes, repeatable | Days to weeks; never exactly repeatable |
| Risk to users | None | Some: real people see the candidate |
| Comparisons | Paired: both systems on the same items | Randomized: different users get different systems |
| What it misses | Inputs nobody thought of; the effect on user behavior | Rare failures (too few cases to notice); anything not logged |

Offline evaluation is the **gate**: nothing ships that fails it. Online evaluation is the **truth**: it
decides whether what shipped is actually better, and it supplies the new test cases that make the next
offline evaluation more realistic.

### A staged release

Between "passes offline" and "serves everyone" sit stages that expose a candidate to more traffic only
as it earns trust:

```mermaid
flowchart TB
    T["Unit tests with fake models<br/>control flow, parsing, errors"] --> O["Offline evaluation<br/>golden set, paired gate"]
    O --> SH["Shadow<br/>candidate runs on copies of live<br/>requests; users see production"]
    SH --> CA["Canary<br/>1–5% of users see the candidate;<br/>automatic rollback on guardrails"]
    CA --> AB["A/B test or gradual rollout<br/>randomized by user; primary<br/>and guardrail metrics"]
    AB --> F["Full release<br/>continuous monitoring (§12.17)"]
    SH -. "worse" .-> X["Stop: back to build"]
    CA -. "guardrail breached" .-> X
    AB -. "no improvement / harm" .-> X
```

*Figure 12.2 — A staged release: each stage sees more real traffic, and each has a way back.*

**Shadow deployment.** The candidate receives a copy of each live request, and its response is logged
but never shown. You learn its latency, cost, error rate and output distribution on real inputs, and you
can compare its answers with production's using a judge or a diff, all without user risk. Two cautions.
Shadowing doubles model spend for the shadowed traffic, so shadow a sample. And a shadow must have no
side effects: an agent in shadow mode must not send the email or issue the refund, so its tools are
replaced with recorders (§9.14).

**Canary.** A small share of users, often 1 to 5 percent, are served by the candidate. The canary
watches **guardrail metrics**, the ones that must not get worse: error rate, latency percentiles, cost per
request, refusal rate, safety-filter hits, complaint rate. A breach rolls the canary back automatically;
nobody needs to be awake.

**A/B test.** Users are randomly assigned to production or the candidate, and a **primary metric**
(task success, thumbs-up rate, resolution without escalation) decides. Randomize by user or session, not
by request, so a person's experience is consistent and their outcomes are independent of other users'.
Fix the sample size or use a sequential method: checking the p-value every day and stopping at the first
significant result produces false winners, as §12.17 measures.

### How the two connect

Offline scores are proxies. A candidate that wins offline should also win online, and if that stops
happening, the golden set no longer represents your traffic. Keep a record, release by release, of the
offline difference and the online difference. When they disagree, investigate the slices: usually a
kind of request that is common in production is missing or rare in the golden set (§12.3).

The traffic itself feeds the offline set. Traces of failures reported by users, low-rated answers,
escalations and samples flagged by online judges are reviewed, labeled, and added as new cases, with the
production answer stored as a known failure (§12.17).

> [!WARNING]
> **Common mistakes**
> - **Shipping on offline evaluation alone.** It checks the cases you thought of; real traffic contains
>   the ones you did not.
> - **"Testing in production" with no offline gate.** Users find the regressions for you, at full cost.
> - **Shadow traffic with live tools.** The shadow agent sends real emails. Stub every side effect.
> - **Randomizing by request.** One user sees both versions in one conversation, and the outcomes of
>   their requests are not independent.
> - **No guardrail metrics.** A candidate that improves the primary metric while doubling latency or
>   cost is not an improvement.

> [!IMPORTANT]
> **Interview focus:** "How would you roll out a new model or prompt?" Offline gate on a golden set with
> paired statistics; shadow traffic to learn latency, cost and output differences without user risk; a
> canary with automatic rollback on guardrail metrics; then an A/B test randomized by user, with a
> sample size fixed in advance or a sequential test, and monitoring after full release. Every stage has
> a rollback.

> **Key takeaways**
> - Offline: cheap, repeatable, comparable, but limited to the questions you anticipated.
> - Online: real questions and outcomes, but noisy, slow and with real users at risk.
> - Shadow traffic finds operational and behavioral differences without showing users anything.
> - A canary limits the damage; an A/B test measures the effect with enough users to decide.
> - Every stage needs a rollback that is one command and has been rehearsed.

---

## 12.3 Golden Datasets

> **In plain words.** A golden set is the fixed exam every version takes. To be useful it must contain the
> cases that matter, be labeled consistently, be free of items the system has already seen, and be large
> enough that a real difference shows up as more than noise. This section builds one and measures each of
> those properties on real data.

A **golden dataset** is the fixed set of cases on which every candidate is judged: inputs, the behavior
expected for each, and enough metadata to slice the results. It is the most valuable artifact an LLM team
owns, more valuable than any prompt, because every decision passes through it. Chapter 4 (§4.10) and
Chapter 6 (§6.14) built small ones; this section covers how to build one that a release decision can
rest on: where the cases come from, how they are labeled, whether they leak, and how many you need.

### What an item contains

```json
{"id": "refund-0142", "input": "I was charged twice for order A-1002, can I get one back?",
 "expected": {"must": ["identify the duplicate charge", "offer a refund of one charge"],
              "must_not": ["promise a refund before checking the order"],
              "reference": "..."},
 "slices": ["billing", "refund", "en"], "difficulty": "medium",
 "source": "production-2026-10", "added": "2026-11-03", "label_by": "annotator-07"}
```

The expected behavior can take several forms, and one dataset usually mixes them: an exact answer for
closed questions (a label, a number, a JSON object), a reference answer for semantic comparison, a
**rubric** of must and must-not criteria for open-ended answers, or a check that code can run (the SQL
returns these rows, the tests pass). Rubrics are what make open-ended items gradeable by a judge (§12.5)
and by people alike.

### Where the cases come from

| Source | Strength | Weakness |
|---|---|---|
| Production traces, sampled | The real distribution of requests | Mostly easy, frequent cases; needs PII redaction (§11.16) |
| Domain experts | Correct expectations; knows the hard cases | Slow, expensive; experts write tidier inputs than users |
| Incidents and complaints | Proven failure modes | Few of them, at first |
| Adversarial and red-team cases | Safety, injection, policy (§4.8, §9.16) | Not representative of normal traffic |
| Synthetic, generated by a model | Cheap coverage of rare slices | Fluent and uniform; can share the system's blind spots |

A good golden set mixes all five, and records the source of every item so that its scores can be
reported per source. Stratify the production sample: sample uniformly within each slice rather than over
all traffic, or the set will contain hundreds of greetings and two refund disputes. Synthetic items must
be reviewed by a person before they enter the set, and they should not be generated by the model under
test: a model grading questions it wrote itself is grading its own style.

### Slices

An overall score averages over everything, and averages hide regressions. Tag every item with the
**slices** that matter to the product: intent or task type, language, input length, user tier, risk
category, and source. §12.9 shows a candidate whose overall score fell by 3 points while one slice lost
89 points. A slice can only show such a loss if it has enough items, so set a minimum per slice (tens,
not single digits), and oversample rare but important slices.

### Labeling

Expected behavior is written by people, and people disagree. Three practices make labels trustworthy:

- **Guidelines with examples.** A one-page rubric per task, with borderline cases and how to decide them.
  Most disagreement comes from cases the guidelines do not cover.
- **Double labeling on a sample.** Two annotators label the same items independently, and you measure
  their agreement: raw agreement and **Cohen's kappa**, which corrects for agreement expected by chance.
  On pairwise preference judgments of open-ended answers, even expert annotators agree with each other
  only about two times in three (§12.5 measures 65.5 percent); that agreement is the ceiling any automatic
  grader can be expected to reach.
- **Adjudication.** Disagreements go to a third person or a discussion, and the outcome updates the
  guidelines.

### Contamination: is the test already in the training data?

A score measures generalization only if the test items were not seen during training. When they were,
the model can recall answers instead of working them out, and the score overstates what it will do on
new inputs. Chapter 2 warned that a loss that looks too good is often a leak. For LLM applications
contamination has three forms: test items in the pretraining data of the model (which you cannot
inspect for hosted models), test items in your fine-tuning data or few-shot examples, and test items
in the retrieval index. The last two are under your control, and they are checked with text overlap.

The listing below runs three overlap checks between the training and test splits of the TREC question
dataset used in Chapter 4, and then measures what a leak is worth to a model that memorizes: a
nearest-neighbour "classifier" that copies the label of the most similar training question.

```python
"""contamination.py — is the test set already in the training data? Three checks on TREC, and what a
leak does to a score."""
import re

import numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer

from eval_stats import wilson_interval

data = load_dataset("SetFit/TREC-QC")
train, test = list(data["train"]), list(data["test"])


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())          # lowercase, punctuation and spacing ignored


def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    w = words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


# 1. The 13-gram rule used for web-scale contamination reports: any shared 13-word sequence.
train_13 = set().union(*(ngrams(r["text"], 13) for r in train))
long_enough = [t for t in test if len(words(t["text"])) >= 13]
flagged_13 = [t for t in long_enough if ngrams(t["text"], 13) & train_13]
print(f"1. 13-gram overlap: {len(long_enough)} of {len(test)} test questions have 13 or more words;\n"
      f"   {len(flagged_13)} of them share a 13-gram with the training set")

# 2. Exact duplicates after normalization.
train_by_text: dict[str, list[dict]] = {}
for r in train:
    train_by_text.setdefault(" ".join(words(r["text"])), []).append(r)
exact = [t for t in test if " ".join(words(t["text"])) in train_by_text]
disagree = [t for t in exact
            if any(r["label_coarse_original"] != t["label_coarse_original"]
                   for r in train_by_text[" ".join(words(t["text"]))])]
print(f"2. exact duplicates (normalized): {len(exact)} test questions; {len(disagree)} of them carry a "
      f"different label in the training set")
for t in disagree:
    labels = sorted({r["label_coarse_original"] for r in train_by_text[" ".join(words(t["text"]))]})
    print(f"   {t['text']!r}: test label {t['label_coarse_original']}, training label {', '.join(labels)}")

# 3. Near duplicates: Jaccard similarity of word 3-gram sets, against every training question.
train_3 = [ngrams(r["text"], 3) for r in train]
best = []
for t in test:
    sims = [jaccard(ngrams(t["text"], 3), s) for s in train_3]
    i = int(np.argmax(sims))
    best.append((sims[i], t, train[i]))
for threshold in (0.5, 0.7, 0.9):
    print(f"3. near duplicates, 3-gram Jaccard >= {threshold}: "
          f"{sum(s >= threshold for s, _, _ in best)} test questions")
print("   examples just below an exact match:")
shown = 0
for s, t, r in sorted(best, key=lambda x: -x[0]):
    if s < 1.0 and shown < 4:
        print(f"   {s:.2f}  test: {t['text']!r}\n         train: {r['text']!r}")
        shown += 1

# What a leak does: a 1-nearest-neighbour "model" copies the label of the most similar training question.
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit([r["text"] for r in train])
X_train, X_test = vec.transform([r["text"] for r in train]), vec.transform([t["text"] for t in test])
nearest = (X_test @ X_train.T).toarray().argmax(axis=1)
correct = np.array([train[j]["label_coarse_original"] == t["label_coarse_original"]
                    for j, t in zip(nearest, test)])
leaked = np.array([s >= 0.7 for s, _, _ in best])
print("\nnearest-neighbour label copying, accuracy by subset:")
for name, mask in (("all 500", np.ones(len(test), bool)), ("near-duplicate (>= 0.7)", leaked),
                   ("clean (< 0.7)", ~leaked)):
    k, n = int(correct[mask].sum()), int(mask.sum())
    lo, hi = wilson_interval(k, n)
    print(f"   {name:<24} {k:>3}/{n:<3} = {k / n:.3f} (95% CI {lo:.3f}-{hi:.3f})")
```

Output from our run:

```text
1. 13-gram overlap: 16 of 500 test questions have 13 or more words;
   0 of them share a 13-gram with the training set
2. exact duplicates (normalized): 11 test questions; 1 of them carry a different label in the training set
   'What are the twin cities ?': test label LOC, training label DESC
3. near duplicates, 3-gram Jaccard >= 0.5: 33 test questions
3. near duplicates, 3-gram Jaccard >= 0.7: 12 test questions
3. near duplicates, 3-gram Jaccard >= 0.9: 11 test questions
   examples just below an exact match:
   0.71  test: 'What type of currency is used in Australia ?'
         train: 'What type of currency is used in China ?'
   0.67  test: 'Where is the Orinoco River ?'
         train: 'Where is the Orinoco ?'
   0.67  test: 'Who is the Prime Minister of Canada ?'
         train: 'Who is the prime minister of Japan ?'
   0.62  test: 'What is the largest city in the U.S. ?'
         train: 'What is the largest city in the world ?'

nearest-neighbour label copying, accuracy by subset:
   all 500                  364/500 = 0.728 (95% CI 0.687-0.765)
   near-duplicate (>= 0.7)   11/12  = 0.917 (95% CI 0.646-0.985)
   clean (< 0.7)            353/488 = 0.723 (95% CI 0.682-0.761)
```

Four observations.

**The standard long-text check sees almost nothing here.** Contamination reports for web-scale models
commonly flag a test item when it shares a 13-word sequence with the training data (the rule used in
the GPT-3 report, Brown et al., 2020). TREC questions are short: the test questions average 6.5 words,
and only 16 of the 500 reach 13 words, so the rule could inspect 3 percent of the set, and it flagged
none. A check designed for documents is blind to short items. Choose the overlap unit for your data:
whole normalized strings and short n-grams for questions, long n-grams for documents.

**Exact duplicates exist.** Eleven test questions (2.2 percent) appear verbatim in the training split
once case and punctuation are ignored. One of them carries a different label in each split: "What are
the twin cities?" is a location in the test set and a description in the training set. A duplicate with
conflicting labels is a labeling question as much as a leak, and the duplicate check is the cheapest way
to find such items.

**Near duplicates need a threshold, and the threshold needs eyes.** At a 3-gram Jaccard similarity of
0.9 the check finds the same 11 items; at 0.7 it adds one, at 0.5 it reaches 33. The pairs just below an
exact match are not leaks but **template siblings**: the same question about a different country, or
"the U.S." instead of "the world". Whether a sibling counts as contamination depends on what you want
the score to mean. If the product must handle new entities in familiar templates, siblings are fair
test items; if it must handle new kinds of question, they inflate the score. Read a sample of the flagged
pairs before choosing the threshold.

**A memorizing model profits from the leak.** The nearest-neighbour model is right on 11 of the 12
near-duplicate items (0.917) and on 72.3 percent of the clean ones. The interval on the leaked subset is
wide (0.646 to 0.985) because it has 12 items, but the direction is the one to expect: on leaked items a
model can copy instead of generalize. Here the leak moves the overall score by only half a point (0.728
against 0.723 on the clean subset), because only 2.4 percent of the set leaked. On a benchmark where a
third of the items leaked, the same effect would dominate the score. The habit to build is cheap: run the
checks whenever training data, few-shot examples or the index change, and report the score on the clean
subset next to the overall score.

For pretraining contamination of hosted models, overlap checks are impossible because the training data
is not available. The practical defenses are indirect: build test items from material created after the
model's training cutoff; write your own items rather than reusing public benchmarks; compare scores on
original items with scores on paraphrased or perturbed copies (a large drop suggests memorization); and
use membership-inference statistics such as Min-K% Prob (Shi et al., 2024), which flag text on which the
model is unusually confident. None of these proves the absence of contamination; together they make
large leaks visible.

### How many items?

An evaluation set is a sample, and a difference between two systems measured on a sample can be noise.
The question for a release gate is: if the candidate truly is better by some margin, how likely is the
evaluation to show it? That probability is the **power** of the evaluation, and it depends on the number
of items, the size of the true difference, and how the two systems are compared.

Comparing **paired** results, the same items scored under both systems, is far more efficient than
comparing two independent accuracies, because items that both systems get right (or both get wrong)
carry no information about the difference. Only the items on which they disagree matter, and McNemar's
test (Lab 1.4, §4.10) looks only at those. The listing simulates evaluations of different sizes, with the
baseline accuracy and disagreement rate of the two Chapter 4 prompts, and counts how often each test
finds a true improvement of 1 to 5 points.

```python
"""sample_size.py — how many evaluation items does a release gate need? Power of paired and unpaired tests,
simulated with the disagreement rate of two real prompts (Chapter 4: 33 fixed, 50 broken of 500)."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom, norm

results = json.loads(Path("promptopt_results.json").read_text())      # Chapter 4, per-question results
a, b = np.array(results["median on dev"]), np.array(results["best on dev"])
DISAGREE = float((a != b).mean())          # share of items that one prompt gets right and the other not
BASE = float(a.mean())
rng = np.random.default_rng(0)


def power(n: int, delta: float, disagree: float, trials: int = 4000) -> tuple[float, float]:
    """Share of simulated evaluations in which each test finds a difference (two-sided, alpha = 0.05)."""
    fixed_p, broken_p = (disagree + delta) / 2, (disagree - delta) / 2
    both_p = BASE - broken_p                             # baseline right, candidate right
    cells = rng.multinomial(n, [both_p, fixed_p, broken_p, 1 - both_p - fixed_p - broken_p], size=trials)
    both, fixed, broken = cells[:, 0], cells[:, 1], cells[:, 2]
    k, m = np.minimum(fixed, broken), fixed + broken
    p_paired = np.minimum(1.0, 2 * binom.cdf(k, np.maximum(m, 1), 0.5))      # exact McNemar test
    p_base, p_cand = (both + broken) / n, (both + fixed) / n
    pooled = (p_base + p_cand) / 2
    z = (p_cand - p_base) / np.sqrt(np.maximum(2 * pooled * (1 - pooled) / n, 1e-12))
    p_unpaired = 2 * norm.sf(np.abs(z))                                    # two-proportion z-test
    return float((p_paired < 0.05).mean()), float((p_unpaired < 0.05).mean())


print(f"baseline accuracy {BASE:.3f}; the two prompts disagree on {DISAGREE:.1%} of items\n")
deltas = (0.0, 0.01, 0.02, 0.03, 0.05)
print("power to detect a true improvement (paired McNemar / unpaired z-test)")
print(f"{'items':>7}" + "".join(f"{f'+{d * 100:.0f} pts':>16}" for d in deltas))
for n in (100, 200, 500, 1000, 2000, 5000):
    cells = (power(n, d, DISAGREE) for d in deltas)
    print(f"{n:>7}" + "".join(f"{f'{p:.0%} / {u:.0%}':>16}" for p, u in cells))

print("\nthe same question for a small change: candidate and baseline disagree on 5% of items")
for n in (500, 2000):
    cells = (power(n, d, 0.05) for d in deltas)
    print(f"{n:>7}" + "".join(f"{f'{p:.0%} / {u:.0%}':>16}" for p, u in cells))
```

Output from our run:

```text
baseline accuracy 0.660; the two prompts disagree on 16.6% of items

power to detect a true improvement (paired McNemar / unpaired z-test)
  items          +0 pts          +1 pts          +2 pts          +3 pts          +5 pts
    100         3% / 0%         3% / 0%         5% / 0%         6% / 1%        17% / 3%
    200         3% / 0%         5% / 0%         7% / 1%        14% / 2%        33% / 7%
    500         4% / 0%         6% / 0%        16% / 1%        34% / 6%       75% / 33%
   1000         4% / 0%        11% / 1%        33% / 5%       61% / 20%       97% / 76%
   2000         5% / 0%        18% / 2%       57% / 16%       90% / 55%      100% / 99%
   5000         5% / 0%        41% / 8%       93% / 60%      100% / 98%     100% / 100%

the same question for a small change: candidate and baseline disagree on 5% of items
    500         3% / 0%        12% / 0%        45% / 0%        84% / 0%      100% / 22%
   2000         4% / 0%        47% / 0%        98% / 3%      100% / 58%     100% / 100%
```

Read the table as "how often would an evaluation of this size notice an improvement this large?"

**Five hundred items cannot see small improvements.** With these two prompts, which disagree on 16.6
percent of items, a true gain of 3 points is detected in only 34 percent of evaluations of 500 items;
two times in three the gate would say "no difference". Reaching 90 percent power for 3 points takes about
2,000 items, and 1 point takes more than 5,000. The usual analytic approximation for the paired test
agrees: the number of items needed is about $(z_{\alpha/2} + z_\beta)^2 \, p_d / d^2$, where $p_d$ is
the disagreement rate and $d$ the difference to detect. For $p_d = 0.166$, $d = 0.03$ and 90 percent
power it gives about 1,940 items. Turned around, 500 items at 80 percent power can reliably detect only
differences of about 5 points.

**The unpaired test is the wrong tool.** It treats the two accuracies as independent samples, so it
estimates far more noise than there is: with no true difference it never declares one (0 percent
against the nominal 5), and with a real difference it rarely finds it (6 percent at 500 items and 3
points, against 34 percent paired). Comparing the confidence intervals of two accuracies, and calling a
difference real only when the intervals do not overlap, is even more conservative. Score both systems on
the same items and use a paired test.

**Small changes are cheaper to evaluate.** The paired test looks only at items on which the systems
disagree, so a candidate that changes few answers, such as a one-line prompt fix, is judged more
precisely: at a disagreement rate of 5 percent, 500 items detect a 3-point gain 84 percent of the time.
The flip side is that a big rewrite, a new model or a new retrieval pipeline changes many answers and
needs a larger set to be judged with the same confidence.

**The false-positive rate is under control.** In the "+0 pts" column the paired test declares a
difference in 3 to 5 percent of evaluations, at or below its nominal 5 percent; the exact McNemar test
is slightly conservative at small sizes.

Two consequences for practice. First, decide the smallest difference that matters to the product before
choosing the set size, and compute the size from it with your own disagreement rate, which you can
measure from any two previous runs. Second, when the set cannot be made large enough, change the
question: instead of "is the candidate better?", ask "is it not worse by more than a margin we accept?"
(non-inferiority, §12.9), which a set of a few hundred items can often answer.

### Development and held-out splits

A golden set that is used to tune prompts stops measuring generalization: after a few dozen rounds of
"edit, evaluate, keep the best", the prompt fits the set. Chapter 4 (§4.9) measured it: of many sampled
prompts, the one that scored best on the development set (0.633) scored 0.626 on the test set, below a
prompt of median development score (0.573 on development, 0.660 on test). Keep two parts:

- a **development set** that people and optimizers look at freely while building;
- a **held-out test set** that is used only by the release gate, whose items are never shown in prompts,
  examples or debugging sessions, and which is refreshed periodically with new items, because every gate
  decision leaks a little information about it.

### Maintaining the set

Version the dataset like code: every change is a commit, every score records the version it was computed
on (§12.10). Add every diagnosed production failure as a new item, with the failing answer kept as a
known-bad example. Retire items that no longer reflect the product (a discontinued feature, a changed
policy) rather than letting them penalize correct behavior, and record why. When the set changes, rerun
the baseline on the new version before comparing anything with it.

> [!WARNING]
> **Common mistakes**
> - **A set built only from what the team could think of.** Sample production traffic as early as you
>   have any.
> - **No slices, or slices of three items.** Overall averages hide the regressions that matter.
> - **Generating the test set with the model under test, and grading it with the same model.**
> - **Tuning prompts on the test set.** Keep a held-out set that only the gate sees.
> - **Reusing a public benchmark as your golden set.** It is probably in the pretraining data, and it is
>   not your users' distribution.
> - **Choosing the set size by habit.** Two hundred items cannot show a 2-point improvement; compute the
>   power first.

> [!IMPORTANT]
> **Interview focus:** "How would you build an evaluation set for this feature?" Real inputs sampled by
> slice from production, expert cases, past incidents, adversarial cases and reviewed synthetic cases;
> rubrics for open-ended answers; double labeling with agreement measured; contamination checks against
> fine-tuning data, few-shot examples and the index; a held-out split for the gate; a size chosen by power
> for the smallest difference that matters; and a versioned set that grows with every production failure.

> **Key takeaways**
> - Mix real inputs, expert cases, past incidents and adversarial cases; tag each item with its slice and
>   source.
> - Double-label a sample and measure agreement; that agreement is the ceiling for any automated grader.
> - Contamination checks must fit the data: the 13-gram rule could check only 16 of 500 short questions,
>   while duplicate and near-duplicate checks found 11 exact copies.
> - Size the set by power: with pairing, 500 items detected a 3-point gain 34% of the time; about 2,000
>   gave 90%.
> - Develop on one split and report on another: the best prompt on dev was not the best on test.

---

## 12.4 Metrics

> **In plain words.** A metric turns an output into a number, and the choice of metric decides what
> "better" means. Metrics that count shared words or measure embedding similarity are easy to compute but
> can prefer a fluent wrong answer to a reworded correct one. This section shows the failure and matches
> metric families to tasks.

A metric turns an output into a number. The number is only useful if it moves when quality moves, and
most of the art of evaluating LLM applications lies in choosing metrics for which that is true. This
section surveys the families of metrics, shows how the familiar ones fail on open-ended answers, and
ends with the rules for aggregating scores into a decision.

### The families

| Family | Examples | Needs | Good for | Blind to |
|---|---|---|---|---|
| Exact checks | Exact match, label accuracy, regex, JSON schema validity | A gold answer or a rule | Classification, extraction, formats | Correct answers phrased differently |
| Lexical overlap | Token F1, BLEU, ROUGE, chrF | A reference text | Translation and summarization research, near-extractive answers | Meaning: negation, numbers, paraphrase |
| Semantic similarity | Embedding cosine, BERTScore | A reference text | Retrieval, clustering, near-duplicate detection | Negation and small factual changes |
| Entailment | NLI models (§12.8), entailment against a reference or a source | A reference or a source document | Correctness of short facts, faithfulness | Claims the premise does not mention |
| Judged | LLM judge with a rubric (§12.5), human ratings | A rubric; validation against people | Open-ended quality, tone, completeness | Whatever the judge is biased about |
| Executable | Unit tests (pass@k), SQL result match, tool-call outcome in a database (§9.14) | An environment | Code, data queries, agents | Quality beyond the test's reach |
| Behavioral | Refusal rate on benign inputs, violation rate on unsafe ones, format adherence | Labeled behavior sets | Safety and policy | Answer quality |
| Operational | Time to first token, total latency (p50, p95), tokens, cost per request | Logs | Every release | Quality |

The order of the table is also a rule of thumb for choosing graders, repeated from §4.10: use code when
code can decide, a model judge when it cannot, and people to validate the judge and to grade what
matters most.

### How lexical and semantic metrics fail

Overlap metrics were designed for tasks where a good output shares many words with a reference, and
embedding similarity measures whether two texts are about the same thing. Neither measures whether an
answer is right. The listing scores eight answers to two questions with five metrics. Each question has
two correct answers, one reworded and one longer than the reference, and two wrong answers built to look
like the reference: one negated, one with a single token changed. A metric that measures correctness
should score both correct answers above both wrong ones.

```python
"""metric_demo.py — five ways to score an answer against a reference, on answers written to tell them apart:
two correct answers (reworded, longer) and two wrong ones (negated, one token changed) per question."""
import re
from collections import Counter

from sentence_transformers import CrossEncoder, SentenceTransformer

CASES = {   # (question, reference statement): [(kind, candidate answer), ...]
    ("When did the Berlin Wall fall?", "The Berlin Wall fell on 9 November 1989."): [
        ("correct, reworded", "It came down on the night of November 9, 1989."),
        ("correct, longer", "The wall fell on 9 November 1989, when East Germany opened the border."),
        ("wrong, negated", "The Berlin Wall did not fall on 9 November 1989."),
        ("wrong, one token", "The Berlin Wall fell on 9 November 1991.")],
    ("How many moons does Mars have?", "Mars has two moons."): [
        ("correct, reworded", "Two natural satellites orbit Mars: Phobos and Deimos."),
        ("correct, longer", "Mars has two small moons, Phobos and Deimos, possibly captured asteroids."),
        ("wrong, negated", "Mars does not have two moons."),
        ("wrong, one token", "Mars has three moons.")],
}


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def exact(ref: str, cand: str) -> float:
    return float(tokens(ref) == tokens(cand))


def token_f1(ref: str, cand: str) -> float:                 # the SQuAD answer metric
    r, c = tokens(ref), tokens(cand)
    common = sum((Counter(r) & Counter(c)).values())
    return 0.0 if common == 0 else 2 * common / (len(r) + len(c))


def rouge_l(ref: str, cand: str) -> float:                  # F-measure of the longest common subsequence
    r, c = tokens(ref), tokens(cand)
    lcs = [[0] * (len(c) + 1) for _ in range(len(r) + 1)]
    for i, x in enumerate(r):
        for j, y in enumerate(c):
            lcs[i + 1][j + 1] = lcs[i][j] + 1 if x == y else max(lcs[i][j + 1], lcs[i + 1][j])
    k = lcs[-1][-1]
    return 0.0 if k == 0 else 2 * k / (len(r) + len(c))


embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
nli = CrossEncoder("cross-encoder/nli-deberta-v3-xsmall", device="cpu")   # 0 contradiction, 1 entailment


def cosine(ref: str, cand: str) -> float:
    a, b = embedder.encode([ref, cand], normalize_embeddings=True)
    return float(a @ b)


def entailment(ref: str, cand: str, question: str) -> float:
    """Does question + answer state the reference fact? The question resolves words like 'it'."""
    return float(nli.predict([(f"{question} {cand}", ref)], apply_softmax=True)[0, 1])


METRICS = {"exact": exact, "token F1": token_f1, "ROUGE-L": rouge_l, "cosine": cosine,
           "NLI entail": entailment}
print(f"{'candidate':<20}" + "".join(f"{m:>11}" for m in METRICS))
ordered, pairs = Counter(), 0
for (question, ref), candidates in CASES.items():
    print(f"reference: {ref}")
    scores = {kind: {m: f(ref, text, question) if m == "NLI entail" else f(ref, text)
                     for m, f in METRICS.items()} for kind, text in candidates}
    for kind, row in scores.items():
        print(f"  {kind:<18}" + "".join(f"{row[m]:>11.2f}" for m in METRICS))
    for good in (k for k in scores if k.startswith("correct")):
        for bad in (k for k in scores if k.startswith("wrong")):
            pairs += 1
            for m in METRICS:                     # count a pair only if the gap shows at two decimals
                ordered[m] += scores[good][m] - scores[bad][m] >= 0.01
print(f"\ncorrect answer scored above wrong answer, of {pairs} pairs:"
      + "".join(f"  {m} {ordered[m]}" for m in METRICS))
```

Output from our run:

```text
candidate                 exact   token F1    ROUGE-L     cosine NLI entail
reference: The Berlin Wall fell on 9 November 1989.
  correct, reworded        0.00       0.56       0.33       0.64       0.99
  correct, longer          0.00       0.67       0.67       0.87       0.99
  wrong, negated           0.00       0.78       0.78       0.84       0.00
  wrong, one token         0.00       0.88       0.88       0.94       0.00
reference: Mars has two moons.
  correct, reworded        0.00       0.33       0.17       0.65       0.82
  correct, longer          0.00       0.53       0.53       0.75       0.99
  wrong, negated           0.00       0.60       0.60       0.88       0.00
  wrong, one token         0.00       0.75       0.75       0.92       0.00

correct answer scored above wrong answer, of 8 pairs:  exact 0  token F1 0  ROUGE-L 0  cosine 1  NLI entail 8
```

The last line is the result. Of the eight pairs of a correct and a wrong answer, exact match, token F1
and ROUGE-L order **none** correctly, embedding cosine orders one, and the NLI model orders all eight.

**Exact match** gives every candidate 0: no answer repeats the reference word for word, which is what
correct free-text answers do. It is the right metric only when the answer space is closed.

**Token F1 and ROUGE-L prefer the wrong answers.** "The Berlin Wall fell on 9 November 1991" shares
every word but one with the reference and scores 0.88; "It came down on the night of November 9, 1989"
is correct and scores 0.56 and 0.33. The negated answer scores 0.78. Overlap metrics count words, and a
negation or a changed number changes one word.

**Embedding cosine is no better.** The wrong answers score 0.84 to 0.94, and the reworded correct answers
0.64 and 0.65. Sentence embeddings place texts about the same topic close together, and a sentence and
its negation are about the same topic. Use embeddings to retrieve and to cluster, not to grade.

**Entailment works on these cases, given context.** The NLI cross-encoder, asked whether the question
plus the answer entails the reference fact, gives 0.82 to 0.99 to the correct answers and 0.00 to both
kinds of wrong answer. Two cautions keep this result in proportion. These eight answers were written to
separate the metrics, so they show how each metric fails, not how often; §12.8 measures an NLI model on
900 real answers with expert labels. And the question matters: without
it in the premise, "It came down…" says nothing about the Berlin Wall, and the model rightly refuses to
call it entailed. A grader sees only what you give it.

### Choosing metrics for a task

| Task | Primary metric | Add |
|---|---|---|
| Classification, routing, extraction | Exact match or field-level F1 against gold labels | Per-class recall; schema validity |
| Short factual answers | Exact match after normalization, or entailment of the gold fact | Abstention rate on unanswerable items |
| RAG answers (Chapter 6) | Correctness and faithfulness, measured separately (§12.6) | Retrieval recall@k; citation support |
| Summaries | Judged coverage and faithfulness against the source (§12.5, §12.8) | Length; compression ratio |
| Open-ended assistance | Rubric-based judge, validated against human labels | Pairwise preference against production |
| Code and SQL | Tests passed, result set equal | Execution errors; latency |
| Agents | Task success checked in the environment's state; pass^k over repeats (§9.14) | Steps, cost, unsafe actions |
| Every task | Latency percentiles, cost per request, refusal rate | Cost per *correct* answer |

The last row's addition matters more than it looks. A cheaper model that is right 85 percent of the time
can cost more per correct answer than an expensive one that is right 98 percent of the time, once retries
and escalations to people are counted; compare candidates on cost per successful outcome, not cost per
call (§11.17).

### From item scores to a decision

Every item yields a score; a release needs one decision. The rules:

- **Report uncertainty.** A mean over a few hundred items has an interval of several points. Report it
  (Wilson intervals for rates, the bootstrap for anything else; Lab 1.4), and compare systems with paired
  tests (§12.3, §12.9).
- **Prefer pass rates for open-ended scores.** "82 percent of answers meet every must-criterion of the
  rubric" is easier to act on, and to validate against people, than "the mean judge score is 4.1 of 5".
- **Report slices, and watch the worst one.** The overall average can rise while a slice collapses
  (§12.9).
- **Keep one primary metric and several guardrails.** The primary metric decides; guardrails (latency,
  cost, safety, refusal rate) may not get worse by more than a stated margin. Combining them into one
  weighted score hides trade-offs you should make explicitly.
- **Validate every automatic metric against people,** on a sample, before relying on it, and again when
  the task or the judge changes. A metric that disagrees with careful human judgment is measuring
  something else.
- **Expect metrics to be gamed.** Once a number is a target, systems drift toward what raises the number
  (Goodhart's law). Longer answers score higher with many judges (§12.5); answers that copy the
  reference's words score higher with ROUGE. Read samples of outputs, not only scores.

> [!WARNING]
> **Common mistakes**
> - **BLEU or ROUGE for answer correctness.** They reward wrong answers that share words with the
>   reference and penalize right answers that do not.
> - **Embedding similarity as a correctness score.** "Did not fall" sits next to "fell" in embedding
>   space.
> - **One averaged number, no interval, no slices.**
> - **A judge score nobody has compared with human labels.**
> - **Ignoring cost and latency until after release.** They are metrics too, and a release can fail on
>   them alone.

> [!IMPORTANT]
> **Interview focus:** "Which metrics would you use to evaluate an LLM feature?" Match the grader to the
> task: exact checks where an answer is closed, entailment or a validated judge with a rubric where it is
> open, execution for code and agents; measure faithfulness and correctness separately for RAG; always add
> latency, cost per correct answer and safety guardrails; report intervals and slices; and explain why
> BLEU, ROUGE and embedding similarity are poor measures of correctness.

> **Key takeaways**
> - Closed answers deserve exact or programmatic checks; open answers need references with entailment, or
>   a validated judge with a rubric.
> - In the chapter's test, exact match, F1 and ROUGE-L ranked the correct answer first in 0 of 8 pairs,
>   cosine in 1, NLI entailment in 8.
> - For RAG, measure faithfulness and correctness separately.
> - Always add latency, cost per correct answer and safety as guardrail metrics, reported with intervals
>   and by slice.

---

## 12.5 LLM-as-a-Judge

> **In plain words.** An LLM judge grades outputs when no simple check can. It is convenient and often
> good, but it is itself a model with biases: it can prefer the first answer shown, the longer answer, or
> answers from its own family. This section measures a judge against thousands of human judgments and
> shows how to build one you can trust.

Most outputs of an LLM application have no single correct string, and people are too slow and expensive
to grade every one of them on every change. The workable alternative is to have a model grade them: an
**LLM judge** reads the input, the output and a rubric, and returns a verdict. Judges made evaluation of
open-ended answers routine, and they bring a new obligation with them. A judge is a model, with errors
and biases of its own, and a score from a judge that nobody has checked against people is a guess.

### Three formats

| Format | The judge sees | Returns | Use when |
|---|---|---|---|
| Pointwise | One output and a rubric | A score or pass/fail per criterion | Absolute quality bars; monitoring single outputs |
| Pairwise | Two outputs for the same input | Which is better, or a tie | Comparing a candidate with production |
| Reference-guided | The output and a reference answer | Whether they agree on the substance | Questions with known answers that can be phrased many ways |

Pairwise comparison is usually more reliable than absolute scoring, for people and models alike:
"which of these two is better?" is an easier question than "how good is this, from 1 to 10?", and
scores on a 10-point scale drift with the judge's mood and prompt. For release decisions, a pairwise
judge comparing the candidate's answer with production's answer on each golden item maps directly onto
the paired statistics of §12.3. For absolute bars and monitoring, break the rubric into **binary
criteria** ("cites a source", "states the refund amount", "contains no medical advice") and report the
share of outputs meeting each; binary verdicts are easier to validate than a single overall grade.

### Known biases

Studies of LLM judges have found consistent failure modes (Zheng et al., 2023; Wang et al., 2023;
Panickssery et al., 2024):

- **Position bias.** In pairwise comparisons, the verdict depends on which answer is shown first.
- **Length (verbosity) bias.** Longer answers are preferred beyond what their extra content justifies.
- **Self-preference.** Judges favor outputs written by themselves or by models of their own family.
- **Limited competence.** A judge cannot reliably grade what it cannot do: a math proof, code it does not
  run, a fact it does not know.
- **Prompt sensitivity.** Small changes to the judge prompt or rubric move scores, so a judge is a pair
  (model, prompt), and both must be versioned (§12.1).

### Validating a judge against people

The test of a judge is agreement with careful human judgment, compared with how well people agree with
one another. The listing uses MT-Bench's public data (Zheng et al., 2023): 3,355 pairwise votes by experts
on answers from six chatbots to 80 multi-turn questions, and GPT-4's verdicts on the same pairs. It
measures three things. First, agreement: between two different people, and between GPT-4 and a person,
counting ties as a verdict (S1) and leaving out pairs with a tie (S2). Second, how often the preferred
answer is the longer one, for people and for GPT-4 on the same pairs. Third, it runs a small local judge,
Qwen2.5-0.5B-Instruct, on 300 pairs where every annotator picked the same winner, asking in both orders
and reading the verdict from the probabilities of the letters A and B, so that position bias can be
measured directly.

```python
"""judge_bias.py — validate an LLM judge against human labels: agreement, position bias and length bias, on
MT-Bench's expert pairwise judgments (Zheng et al., 2023; CC-BY-4.0)."""
import itertools
import random
from collections import defaultdict

import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_stats import wilson_interval

REPO = "lmsys/mt_bench_human_judgments"
FILES = {"human": "data/human-00000-of-00001-25f4910818759289.parquet",
         "gpt4": "data/gpt4_pair-00000-of-00001-c0b431264a82ddc0.parquet"}
human, gpt4 = (pd.read_parquet(hf_hub_download(REPO, f, repo_type="dataset")) for f in FILES.values())
JUDGE = "Qwen/Qwen2.5-0.5B-Instruct"
N_PAIRS = 300


def verdict(row) -> tuple[tuple, str]:
    """(question, sorted model pair, turn) and the winner's name, or 'tie' (any kind of tie)."""
    first, second = sorted([row.model_a, row.model_b])
    winner = {"model_a": row.model_a, "model_b": row.model_b}.get(row.winner, "tie")
    return (row.question_id, (first, second), row.turn), winner


def agreement(pairs: list[tuple[str, str]]) -> tuple[float, int, float, int]:
    """Share of pairs of verdicts that agree, with ties counted (S1) and without them (S2)."""
    no_ties = [(x, y) for x, y in pairs if "tie" not in (x, y)]
    return (sum(x == y for x, y in pairs) / len(pairs), len(pairs),
            sum(x == y for x, y in no_ties) / len(no_ties), len(no_ties))


votes = defaultdict(list)                                  # pair -> [(annotator, winner)]
for row in human.itertuples():
    key, winner = verdict(row)
    votes[key].append((row.judge, winner))
gpt4_verdict = dict(verdict(row) for row in gpt4.itertuples())

human_pairs = [(x[1], y[1]) for vs in votes.values()
               for x, y in itertools.combinations(vs, 2) if x[0] != y[0]]      # two different people
gpt4_pairs = [(w, gpt4_verdict[key]) for key, vs in votes.items() for _, w in vs]
print("1. agreement on MT-Bench (S1 counts ties as a verdict, S2 leaves out any pair with a tie)")
for name, pairs in (("human vs human", human_pairs), ("GPT-4 vs human", gpt4_pairs)):
    s1, n1, s2, n2 = agreement(pairs)
    print(f"   {name:<15} S1 {s1:.1%} of {n1:,}   S2 {s2:.1%} of {n2:,}")
inconsistent = (gpt4.winner == "tie (inconsistent)").sum()
print(f"   GPT-4 changed its verdict when the answers were swapped on {inconsistent} of {len(gpt4):,} pairs "
      f"({inconsistent / len(gpt4):.1%});\n   the dataset records those as ties")


def answer(row, model: str) -> str:
    conversation = row.conversation_a if row.model_a == model else row.conversation_b
    return conversation[2 * row.turn - 1]["content"]       # the assistant's reply in this turn


tok = AutoTokenizer.from_pretrained(JUDGE)
length = lambda text: len(tok(text)["input_ids"])
rows = {verdict(r)[0]: r for df in (gpt4, human) for r in df.itertuples()}      # the texts of every pair


def longer_rate(decisions: list[tuple[tuple, str]]) -> tuple[float, int]:
    """How often the chosen answer is the longer one, over decisions that are not ties."""
    picks = [(key, w) for key, w in decisions if w != "tie"]
    longer = sum(length(answer(rows[key], w)) > length(answer(rows[key], next(m for m in key[1] if m != w)))
                 for key, w in picks)
    return longer / len(picks), len(picks)


print("\n2. length preference: how often the preferred answer is the longer one")
for name, decisions in (("human votes", [(k, w) for k, vs in votes.items() for _, w in vs]),
                        ("GPT-4 verdicts", [(k, gpt4_verdict[k]) for k in votes])):   # the same pairs
    rate, n = longer_rate(decisions)
    print(f"   {name:<15} {rate:.1%} of {n:,}")

# 3. A small local judge, asked in both orders, on turn-1 pairs where every annotator chose the same winner.
unanimous = [(key, vs[0][1]) for key, vs in votes.items()
             if key[2] == 1 and len({w for _, w in vs}) == 1 and vs[0][1] != "tie"]
sample = random.Random(0).sample(unanimous, N_PAIRS)
SYSTEM = ("You are an impartial judge. Compare two assistant responses to the user's question and decide "
          "which is more helpful, accurate and complete. The order of the responses and their length must "
          "not influence you. Reply with one letter: A or B.")
model = AutoModelForCausalLM.from_pretrained(JUDGE, dtype=torch.float32).eval()
letters = [tok(x, add_special_tokens=False)["input_ids"][0] for x in ("A", "B")]


@torch.no_grad()
def prefers_first(question: str, first: str, second: str) -> float:
    """log P("A") - log P("B") for the first token of the judge's reply: above 0, the first answer wins."""
    user = (f"[Question]\n{question}\n\n[Response A]\n{first}\n\n[Response B]\n{second}\n\n"
            "Which response is better? Answer A or B.")
    turns = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    prompt = tok.apply_chat_template(turns, add_generation_prompt=True, tokenize=False)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)
    logp = model(**ids, logits_to_keep=1).logits[0, -1].log_softmax(-1)
    return (logp[letters[0]] - logp[letters[1]]).item()


calls, consistent, agree_single, agree_swapped, agree_consistent, picks = 0, 0, 0, 0, [0, 0], []
first_chosen = 0
for key, winner in sample:
    row = rows[key]
    x, y = key[1]                                           # the two models, in alphabetical order
    question = row.conversation_a[0]["content"]
    s_xy = prefers_first(question, answer(row, x), answer(row, y))      # x shown first
    s_yx = prefers_first(question, answer(row, y), answer(row, x))      # y shown first
    calls += 2
    first_chosen += (s_xy > 0) + (s_yx > 0)
    choice_xy, choice_yx = (x if s_xy > 0 else y), (y if s_yx > 0 else x)
    agree_single += (choice_xy == winner) + (choice_yx == winner)
    swapped = x if s_xy - s_yx > 0 else y                   # average the two orders
    agree_swapped += swapped == winner
    picks.append((key, swapped))
    if choice_xy == choice_yx:
        consistent += 1
        agree_consistent[0] += choice_xy == winner
        agree_consistent[1] += 1

print(f"\n3. local judge {JUDGE}, {N_PAIRS} turn-1 pairs with a unanimous human winner,\n"
      "   each judged in both orders")
print(f"   chose the answer shown first in {first_chosen} of {calls} calls ({first_chosen / calls:.1%})")
print(f"   same winner in both orders: {consistent} of {N_PAIRS} pairs ({consistent / N_PAIRS:.1%})")
for name, k, n in (("one order (each call)", agree_single, calls),
                   ("both orders averaged", agree_swapped, N_PAIRS),
                   ("consistent pairs only", *agree_consistent)):
    if n == 0:                                              # no pair kept its winner when swapped
        print(f"   agreement with humans, {name:<22} no pairs to count")
        continue
    lo, hi = wilson_interval(k, n)
    print(f"   agreement with humans, {name:<22} {k:>3}/{n:<3} = {k / n:.1%} (95% CI {lo:.1%}-{hi:.1%})")
rate, n = longer_rate(picks)
human_rate, _ = longer_rate(sample)
print(f"   chose the longer answer {rate:.1%} of the time; "
      f"the human winner was the longer one {human_rate:.1%}")
```

Output from our run:

```text
1. agreement on MT-Bench (S1 counts ties as a verdict, S2 leaves out any pair with a tie)
   human vs human  S1 65.5% of 2,367   S2 82.7% of 1,550
   GPT-4 vs human  S1 66.2% of 3,355   S2 85.6% of 2,129
   GPT-4 changed its verdict when the answers were swapped on 380 of 2,400 pairs (15.8%);
   the dataset records those as ties

2. length preference: how often the preferred answer is the longer one
   human votes     68.9% of 2,575
   GPT-4 verdicts  74.4% of 1,364

3. local judge Qwen/Qwen2.5-0.5B-Instruct, 300 turn-1 pairs with a unanimous human winner,
   each judged in both orders
   chose the answer shown first in 600 of 600 calls (100.0%)
   same winner in both orders: 0 of 300 pairs (0.0%)
   agreement with humans, one order (each call)  300/600 = 50.0% (95% CI 46.0%-54.0%)
   agreement with humans, both orders averaged   182/300 = 60.7% (95% CI 55.0%-66.0%)
   agreement with humans, consistent pairs only  no pairs to count
   chose the longer answer 69.7% of the time; the human winner was the longer one 71.0%
```

The run stopped once on its last lines: the small judge never gave the same winner in both orders, so the
"consistent pairs only" row had no pairs to divide by. The listing now prints "no pairs to count" for an
empty row, and the output above is from the second run.

**People disagree more than you might expect.** Two different experts gave the same verdict on 65.5
percent of 2,367 pairs of votes when a tie counts as a verdict (S1), and on 82.7 percent of 1,550 when
pairs involving a tie are left out (S2). That is the ceiling for any judge: a judge that agreed with one
annotator every time would disagree with the others about as often as they disagree with each other.

**GPT-4 reaches the ceiling.** It agrees with an expert on 66.2 percent of 3,355 votes (S1) and 85.6
percent of 2,129 (S2), at least as often as two experts agree. This is the conclusion the MT-Bench authors
drew: a strong judge, with a careful prompt, can stand in for people on this kind of comparison. It is a
result about GPT-4 on MT-Bench, not about every judge on every task, which is why your own judge needs the
same check on your own data.

**Even GPT-4 has a position bias.** On 380 of 2,400 pairs, 15.8 percent, its verdict changed when the two
answers were swapped. MT-Bench's authors judged in both orders and recorded those pairs as ties; a
pipeline that judged in one order would have let the order decide about one comparison in six.

**Both people and GPT-4 prefer longer answers, GPT-4 more so.** The expert's choice was the longer answer
in 68.9 percent of 2,575 votes that were not ties, and GPT-4's in 74.4 percent of 1,364 verdicts on the
same pairs. Longer answers are often better ones, so the human rate is the reference, not 50 percent; the
judge's bias is the gap between the two rates, about five points here. The same comparison, on your
validation set, is the length check of the checklist below.

**The small judge is all position.** Qwen2.5-0.5B-Instruct chose the answer shown first in all 600 calls,
so no pair kept its winner when the order was swapped. Its agreement with people in a single order,
exactly 50.0 percent, follows from that and says nothing about the answers: one of the two orders of every
pair puts the human winner first. Asked in one order, this judge would have reported whichever system was
shown first as the better one, every time.

**Averaging the two orders recovers a weak signal.** If the preference for "A" adds about the same amount
to the log-probability margin whatever the answers are, subtracting the margin with the answers swapped
from the margin in the original order cancels it, and what is left reflects the answers. That difference
agrees with the unanimous human verdict on 182 of 300 pairs, 60.7 percent (95 percent interval 55.0 to
66.0): better than chance, and far from usable. These are the easiest pairs there are, ones on which every
expert agreed, and GPT-4 agrees with an expert on 85.6 percent of all votes without ties. On length, the
averaged verdicts chose the longer answer 69.7 percent of the time and the human winners were the longer
one 71.0 percent: no sign of a preference for length beyond the people's, though a judge this weak gives
little to measure.

The lesson for practice is the order of operations. Measure position bias before reading any other number
from a judge, because a judge that always picks one side produces agreement figures that look like data.
Judge in both orders; read the rate of inconsistent pairs as a quality signal (here 15.8 percent for GPT-4
and 100 percent for the small model); and validate against people before trusting a single verdict.

### Building a judge you can trust

1. **Write the rubric first,** as criteria a person could apply without discussion. If two annotators
   cannot agree on the rubric, no model will apply it consistently.
2. **Label a validation sample by hand,** a few hundred items, with a double-labeled subset to measure
   human agreement. That agreement is the ceiling to compare the judge with.
3. **Choose the judge model,** preferably stronger than the model being judged and, where possible, from a
   different family, to limit self-preference.
4. **Neutralize position.** Judge every pair in both orders, and count a win only if it survives the swap
   (or average the two scores); report the rate of inconsistent pairs as a quality signal of the judge.
5. **Control length.** Tell the judge that length is not a merit, and check: compare the judge's
   preference for longer answers with the people's on the validation sample.
6. **Ask for structured verdicts.** A fixed schema (criterion, verdict, short reason) through structured
   outputs (§4.5) makes verdicts parseable and auditable. A short reason written before the verdict often
   helps on hard criteria; measure it on your validation set rather than assuming it.
7. **Measure agreement with the labels,** with raw agreement and Cohen's kappa, per criterion and per
   slice; inspect disagreements, fix the rubric or the judge prompt, and repeat on fresh items.
8. **Pin and version the judge,** model ID and prompt, and re-validate when either changes. Some current
   models reject sampling parameters such as `temperature`, so a judge cannot always be made
   deterministic; measure how often it gives the same verdict twice, and take the majority of three calls
   where single calls are too noisy.
9. **Audit continuously.** Send a small random sample of judged items to people every week, and track
   judge-human agreement over time like any other metric.

### Costs and how to reduce them

A judge call per item doubles the cost of an evaluation run, and pairwise judging in both orders
quadruples it. Three economies keep it affordable: cache verdicts by (judge version, input, output) so
unchanged outputs are never re-judged; use a cheap judge for every item and a strong judge, or a person,
only where the cheap one is uncertain or where the two systems disagree; and run judged metrics on the
changes that need them (prompt, model, retrieval) rather than on every commit (§12.1).

> [!WARNING]
> **Common mistakes**
> - **An unvalidated judge.** Its scores may track length, position or its own style instead of quality.
> - **Judging in one order only.** Position bias then decides a share of the comparisons.
> - **The same model as generator and judge,** grading its own answers.
> - **A 1–10 score with no anchors.** Use binary criteria or pairwise comparison with a rubric.
> - **Changing the judge mid-project** and comparing new scores with old ones.

> [!IMPORTANT]
> **Interview focus:** "How do you know your LLM judge is right?" Validate it against human labels on a
> sample, with human–human agreement as the ceiling; check position bias by swapping orders and length
> bias by comparing its preference for longer answers with people's; mitigate with both-order judging,
> rubrics of binary criteria, a judge from another model family, and structured verdicts; pin the judge's
> model and prompt, and keep auditing a sample against people after launch.

> **Key takeaways**
> - Validate every judge against human labels on your task; agreement between people is the ceiling.
> - Check position bias by judging each pair in both orders, and length bias by comparing the judge's
>   preference for longer answers with people's.
> - Prefer binary criteria in a rubric, structured verdicts, and a judge from another model family.
> - Pin the judge's model and prompt version; a new judge is a new ruler.
> - Keep auditing a sample against people after launch.
> - On MT-Bench, GPT-4 agreed with experts as often as experts agree with each other (85.6% against 82.7%,
>   ties left out), yet changed its verdict on 15.8% of pairs when the answers were swapped; a 0.5B judge
>   picked the first answer in all 600 calls.

---

## 12.6 RAGAS

> **In plain words.** RAGAS packages common RAG metrics: is the answer supported by the retrieved context,
> does it address the question, did retrieval find and rank the right passages. Most of its metrics are
> computed by an LLM judge, so they are only as good as that judge. This section runs them with a small
> local judge and checks them against human hallucination labels.

RAGAS (Es et al., 2023) is an open-source library of evaluation metrics for RAG systems and, increasingly,
for LLM applications in general. Chapter 6 (§6.14) used three of its metrics with Claude as the judge.
This section looks at the library as an engineering dependency: what its metrics compute, how many model
calls they make, what happens when the judge is weak, and what must be checked before its numbers enter a
release gate.

### The metrics

RAGAS 0.4 groups its metrics in `ragas.metrics.collections`. The ones a RAG team uses most:

| Question | Metric | Needs a reference? | How it is computed |
|---|---|---|---|
| Is the answer supported by the retrieved context? | `Faithfulness` | No | The judge splits the answer into statements, then checks each against the context; score = share supported |
| Same question, whole answer at once | `ResponseGroundedness` | No | Two judge prompts each rate grounding 0, 1 or 2; the average, scaled to 0–1 |
| Does the answer address the question? | `AnswerRelevancy` | No | The judge writes questions the answer would answer; their embedding similarity to the real question |
| Were the useful passages ranked first? | `ContextPrecisionWithReference`, `ContextPrecisionWithoutReference` | Optional | The judge marks each passage useful or not; precision weighted by rank |
| Did retrieval find everything needed? | `ContextRecall` | Yes | The judge checks whether each statement of the reference can be attributed to the context |
| Is the answer correct? | `FactualCorrectness`, `AnswerCorrectness` | Yes | Claims of the answer and the reference are compared |
| Does retrieved context lead the answer astray? | `NoiseSensitivity` | Yes | How often the answer makes incorrect claims that relevant or irrelevant passages support |
| Did the agent use the right tools and reach the goal? | `ToolCallAccuracy`, `AgentGoalAccuracyWithReference`, `TopicAdherence` | Yes | Comparison with expected calls or goals |
| String metrics, no judge | `ExactMatch`, `RougeScore`, `BleuScore`, `SemanticSimilarity` | Yes | As in §12.4 |

Two properties of this list matter in practice. First, most metrics are **judged**: every score is the
output of one or more prompts sent to a model you choose, so the metric's quality is the judge's quality,
and its cost is the judge's cost. Second, the metrics come in reference-free and reference-based forms.
Reference-free metrics (faithfulness, relevancy) can run on live traffic; reference-based ones
(recall, correctness) need a golden set with reference answers (§12.3).

### What a metric costs

`Faithfulness` makes at least two judge calls per answer: one to break the answer into statements, one to
classify every statement against the context. Both calls include the context, so their input grows with
the retrieved text, and a parse failure in either one costs a retry. On a golden set of 500 answers with
5,000-token contexts, one faithfulness run sends several million input tokens to the judge. Budget it,
cache judged results by (judge version, metric version, input, output), and run the judged metrics on the
changes that can affect them (§12.1).

### A weak judge, measured

Can a small model you run yourself serve as the RAGAS judge? The listing points RAGAS at
Qwen2.5-0.5B-Instruct behind the OpenAI-compatible local server of §7.2, scores 40 RAGTruth question
answering responses (20 that the annotators found clean, 20 with a labeled hallucination), and counts the
judge calls, the time, the responses the metric could not score, and how well the score separates the two
groups. RAGAS asks the judge for JSON through the `instructor` library; the `MD_JSON` mode requests the
JSON inside the reply text, which works with servers that ignore OpenAI's `response_format` parameter.

```python
"""ragas_local.py — RAGAS faithfulness with a small local judge (Qwen2.5-0.5B behind the OpenAI-compatible
server of §7.2), checked against RAGTruth's expert labels before anyone trusts it."""
import asyncio
import json
import time

import httpx
import instructor
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness
from sklearn.metrics import roc_auc_score

N_EACH = 20
data = pd.read_parquet(hf_hub_download("wandb/RAGTruth-processed", "data/test-00000-of-00001.parquet",
                                       repo_type="dataset"))
qa = data[(data.task_type == "QA") & (data.quality == "good")]
labeled = qa.hallucination_labels.map(lambda s: len(json.loads(s)) > 0)
sample = pd.concat([qa[~labeled].sample(N_EACH, random_state=1), qa[labeled].sample(N_EACH, random_state=1)])
truth = np.r_[np.zeros(N_EACH), np.ones(N_EACH)]           # 1 = the annotators found a hallucination

calls = 0


async def count_call(request: httpx.Request) -> None:
    global calls
    calls += 1


client = AsyncOpenAI(base_url="http://127.0.0.1:8001/v1", api_key="local",
                     http_client=httpx.AsyncClient(timeout=600, event_hooks={"request": [count_call]}))
# MD_JSON asks for JSON in the reply text: it works with servers that ignore response_format.
judge = llm_factory("Qwen/Qwen2.5-0.5B-Instruct", client=client, mode=instructor.Mode.MD_JSON,
                    max_tokens=1024)
faithfulness = Faithfulness(llm=judge)


async def main() -> None:
    scores, errors, start = [], [], time.perf_counter()
    for r in sample.itertuples():
        try:
            result = await faithfulness.ascore(user_input=r.query, response=r.output,
                                               retrieved_contexts=[r.context])
            scores.append(result.value)
        except Exception as error:                                  # a reply the metric could not parse
            scores.append(np.nan)
            errors.append(type(error).__name__)
    scores = np.array(scores, dtype=float)
    ok = ~np.isnan(scores)
    print(f"{len(sample)} RAGTruth QA answers ({N_EACH} clean, {N_EACH} with a labeled hallucination)")
    print(f"judge calls: {calls} ({calls / len(sample):.1f} per answer), "
          f"{(time.perf_counter() - start) / len(sample):.1f} s per answer")
    print(f"scored: {ok.sum()} of {len(sample)}; failed: {len(errors)} "
          f"({', '.join(sorted(set(errors))) or 'none'})")
    for name, mask in (("clean", truth == 0), ("hallucinated", truth == 1)):
        print(f"   mean faithfulness, {name:<12} {np.nanmean(scores[mask]):.2f} "
              f"over {int((ok & mask).sum())} answers")
    if ok.sum() and len(set(truth[ok])) == 2:
        auc = roc_auc_score(truth[ok], 1 - scores[ok])
        print(f"AUROC of (1 - faithfulness) against the labels: {auc:.2f}")


asyncio.run(main())
```

Output from our run:

```text
Max retries exceeded. Total attempts: 4 (ValidationError)
40 RAGTruth QA answers (20 clean, 20 with a labeled hallucination)
judge calls: 81 (2.0 per answer), 78.0 s per answer
scored: 37 of 40; failed: 2 (IncompleteOutputException, InstructorRetryException)
   mean faithfulness, clean        0.87 over 19 answers
   mean faithfulness, hallucinated 0.85 over 18 answers
AUROC of (1 - faithfulness) against the labels: 0.55
```

**The score does not separate good answers from bad ones.** The judge gave the clean answers a mean
faithfulness of 0.87 and the answers with a labeled hallucination 0.85. As a detector, one minus the score
has an AUROC of 0.55 against the experts' labels, close to the 0.5 of a coin toss. Both means are high
because a judge this small accepts almost every statement as supported: it rarely finds the unsupported
one, which is the only thing the metric is for. Nothing in the numbers themselves warns you. A dashboard
showing "faithfulness 0.86" looks like a healthy system whichever answers it was given.

**Three answers got no score, and the output reports two failures.** One judge reply was cut off at the
1,024-token limit (`IncompleteOutputException`); for another, the judge never produced JSON that fitted
the expected schema in four attempts (`InstructorRetryException`, the "Max retries exceeded" line at the
top of the output). The third raised no error at all: RAGAS returns NaN when the judge extracts no
statements from the answer or returns no verdicts, so the score is simply missing. Averages that skip NaN
would hide all three, which is why the listing counts the answers scored separately from the exceptions.
On a golden set, report the share of items scored next to the score, and treat a falling share as a
failure of the evaluation.

**The cost is real even with a free judge.** Faithfulness made 81 judge calls for 40 answers, two per
answer as designed: one to split the answer into statements, one to judge the statements against the
context. Each answer took 78 seconds on this laptop's CPU, so 40 answers took 52 minutes, and a golden set
of 500 would take about 11 hours. A hosted judge is far faster, and then every one of those calls, each
carrying the whole context, is billed.

What to do instead depends on the purpose. For a release gate, use a judge strong enough to do the task, a
frontier model or a capable open model of several billion parameters, and validate it on labeled answers
exactly as here before it gates anything: if the AUROC is not clearly above chance, the metric is not
measuring faithfulness. For every answer in production, a small trained classifier is cheaper and, as
§12.8 measures on the same dataset, can be much better than a weak judge.

### Using RAGAS responsibly

- **Choose and validate the judge.** Run the metrics on a few hundred answers that people have labeled
  (your own, or a public set such as RAGTruth for a sanity check), and compare: agreement on clearly good
  and clearly bad answers, the AUROC of the score against the label, and the failure rate.
- **Count failures, never drop them silently.** A metric that fails to parse a judge reply on the hard
  cases and averages over the easy ones reports a flattering number. Report the share of items scored.
- **Pin versions.** The metric prompts are part of the library; an upgrade can change scores without any
  change to your system. Pin the RAGAS version and the judge model, and re-baseline after an upgrade.
- **Read the intermediate output.** Faithfulness exposes the statements and the verdicts; for a sample of
  low scores, check whether the judge extracted sensible statements and judged them correctly.
- **Use reference-free metrics online, reference-based ones offline.** Faithfulness on a sample of live
  answers is a useful monitor (§12.17); correctness needs the golden set.
- **Treat synthetic test sets with care.** RAGAS can also generate questions from your documents. Such
  sets are useful for coverage, and share the weaknesses of all synthetic data (§12.3): review them, and
  keep real questions in the golden set.

> [!WARNING]
> **Common mistakes**
> - **Trusting a judged metric because a library computed it.** The library supplies prompts; the judge
>   supplies the quality.
> - **A small or local judge without validation.** It can fail to follow the output format, or give
>   scores unrelated to the truth.
> - **Comparing scores across RAGAS versions or judges.**
> - **Running every judged metric on every commit.** It is slow and expensive; gate on the changes that
>   matter.

> [!IMPORTANT]
> **Interview focus:** "How would you evaluate a RAG pipeline, and what are the limits of RAGAS?" Separate
> retrieval (context precision and recall) from generation (faithfulness, relevancy) and end-to-end
> correctness; note that the metrics are LLM-judged, so they cost calls, depend on the judge's quality and
> version, and must be validated against human labels, with failures counted, before they gate a release.

> **Key takeaways**
> - Separate retrieval metrics (context precision and recall) from generation metrics (faithfulness,
>   relevancy) and end-to-end correctness.
> - Reference-free metrics can run on live traffic; reference-based ones need a golden set.
> - Each metric costs several judge calls per item, and its quality and version follow the judge's.
> - Validate a metric against human labels, and count its failures, before it gates a release.
> - With a 0.5B judge, faithfulness scored clean and hallucinated answers alike (0.87 against 0.85, AUROC
>   0.55), left 3 of 40 unscored, and took 78 s per answer on a CPU.

---

## 12.7 DeepEval

> **In plain words.** DeepEval runs evaluations as tests: test cases, metrics with thresholds, and a
> pytest-style runner that fails when a metric falls below its threshold. That fits naturally into CI. But
> a threshold per test case is not a comparison with production, so a framework complements a release gate
> rather than replacing it.

DeepEval is an open-source evaluation framework built around one idea: **an evaluation is a test**. A
test case holds an input, the system's output and any context; a metric scores it; and `assert_test`
fails the test when the score is below a threshold, inside ordinary pytest. The result fits the tools
engineers already use: test files in the repository, a test runner in CI (§12.11), failures that block a
merge.

### The pieces

| Piece | What it is |
|---|---|
| `LLMTestCase` | One interaction: `input`, `actual_output`, and optionally `expected_output`, `retrieval_context`, `tools_called` |
| `ConversationalTestCase` | A multi-turn conversation, for chat metrics |
| Metrics | Objects with `measure()`, a `score`, a `threshold` and a `reason` |
| `assert_test(case, metrics)` | Measures every metric and fails if any is below its threshold |
| `EvaluationDataset`, `Golden` | A golden set (§12.3) whose items are turned into test cases by running the system |
| `deepeval test run file.py` | Runs the tests through pytest and prints a table of metric results |

DeepEval 4.3 ships many metrics. The groups that matter for text applications:

| Group | Metrics |
|---|---|
| Custom criteria | `GEval` (a rubric scored by a judge), `DAGMetric` (a decision tree of judged checks) |
| RAG | `FaithfulnessMetric`, `AnswerRelevancyMetric`, `ContextualPrecisionMetric`, `ContextualRecallMetric`, `ContextualRelevancyMetric`, `HallucinationMetric` |
| Agents and tools | `TaskCompletionMetric`, `ToolCorrectnessMetric`, `ArgumentCorrectnessMetric`, `PlanAdherenceMetric`, `StepEfficiencyMetric` |
| Conversations | `ConversationCompletenessMetric`, `KnowledgeRetentionMetric`, `RoleAdherenceMetric`, `TurnFaithfulnessMetric` |
| Safety and policy | `ToxicityMetric`, `BiasMetric`, `PIILeakageMetric`, `MisuseMetric`, `NonAdviceMetric` |
| Deterministic | `ExactMatchMetric`, `PatternMatchMetric`, `JsonCorrectnessMetric` |

As with RAGAS, most of these are judged by a model, with the same consequences: cost per call, judge
quality, and validation against people (§12.5).

**G-Eval.** `GEval` implements the method of Liu et al. (2023): from a natural-language criterion, the
judge first writes a list of evaluation steps (or you supply them), then scores the test case against the
steps; the score is normalized to between 0 and 1. With judges that expose token probabilities, the score
is the probability-weighted average of the possible ratings, which is smoother than a single sampled
number; Claude does not expose them, so with Claude the score is the judge's stated rating. Writing the
evaluation steps yourself, instead of letting the judge generate them, removes one call per run and one
source of variation between runs.

**Custom metrics.** Subclassing `BaseMetric` turns any scorer into a DeepEval metric: a classifier, a
regular expression, a call to a service. The listing defines one around HHEM-2.1-Open, the hallucination
classifier measured in §12.8, so that a faithfulness check runs as a test with no judge calls at all.

### Evaluations as tests

The listing has two tests. The first runs the HHEM metric over eight labeled RAGTruth answers, four clean
and four with a hallucination found by the annotators, with each case named for its label, so the output
shows directly whether the metric fails the right cases. The second is a G-Eval rubric for a
customer-support policy, judged by Claude; it is skipped when no API key is present, which is how such
tests behave on a contributor's machine or a forked pull request (§12.11).

```python
"""test_deepeval.py — LLM checks as pytest tests with DeepEval: a local faithfulness metric (HHEM, §12.8) on
labeled RAGTruth answers, and a G-Eval rubric judged by Claude (skipped without an API key).
Run: deepeval test run test_deepeval.py"""
import json
import os

import pandas as pd
import pytest
from deepeval import assert_test
from deepeval.metrics import BaseMetric, GEval
from deepeval.models import AnthropicModel
from deepeval.test_case import LLMTestCase, SingleTurnParams
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification


class HHEMFaithfulness(BaseMetric):
    """Is the output supported by the retrieved context? HHEM-2.1-Open's P(consistent); no LLM calls."""
    _model = None

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    @property
    def __name__(self):
        return "HHEM faithfulness"

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        if HHEMFaithfulness._model is None:                     # load once, on first use
            HHEMFaithfulness._model = AutoModelForSequenceClassification.from_pretrained(
                "vectara/hallucination_evaluation_model", trust_remote_code=True).eval()
        premise = "\n\n".join(test_case.retrieval_context)
        self.score = HHEMFaithfulness._model.predict([(premise, test_case.actual_output)])[0].item()
        self.success = self.score >= self.threshold
        self.reason = f"P(consistent) = {self.score:.2f}, threshold {self.threshold}"
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)


def ragtruth_cases(n_each: int = 4) -> list:
    """Labeled RAG answers: n clean and n with an annotated hallucination, from RAGTruth's QA test split."""
    data = pd.read_parquet(hf_hub_download("wandb/RAGTruth-processed", "data/test-00000-of-00001.parquet",
                                           repo_type="dataset"))
    qa = data[(data.task_type == "QA") & (data.quality == "good")]
    labeled = qa.hallucination_labels.map(lambda s: len(json.loads(s)) > 0)
    cases = []
    for name, rows in (("clean", qa[~labeled]), ("hallucinated", qa[labeled])):
        for i, r in enumerate(rows.sample(n_each, random_state=0).itertuples()):
            case = LLMTestCase(input=r.query, actual_output=r.output, retrieval_context=[r.context])
            cases.append(pytest.param(case, id=f"{name}-{i}"))
    return cases


@pytest.mark.parametrize("test_case", ragtruth_cases())
def test_answer_is_grounded(test_case: LLMTestCase):
    assert_test(test_case, [HHEMFaithfulness(threshold=0.5)])


@pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="needs ANTHROPIC_API_KEY")
def test_refund_reply_follows_policy():
    policy = GEval(name="Refund policy", threshold=0.7,
                   criteria="The reply refuses a refund outside the 30-day window, says why, and offers the "
                            "next step. It never promises a refund the policy does not allow.",
                   evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
                   # no temperature: current Claude models do not accept sampling settings
                   model=AnthropicModel(model="claude-sonnet-5-5"))
    case = LLMTestCase(input="I bought this 45 days ago and want my money back.",
                       actual_output="Refunds are available within 30 days of delivery, so I can't "
                                     "refund this order. I can connect you with the warranty team if "
                                     "the item is faulty.")
    assert_test(case, [policy])
```

Output from our run. We ran `deepeval test run test_deepeval.py --color no --display failing` with
`PYTEST_ADDOPTS="-vv --tb=no -rfs"`, for one line per test, no tracebacks and a results table of the
failing cases only; pytest's session header and timing table and DeepEval's closing advertisement are
left out:

```text
========================================== test session starts ==========================================
collecting ... collected 9 items

test_deepeval.py::test_answer_is_grounded[clean-0]
PASSED
test_deepeval.py::test_answer_is_grounded[clean-1]
PASSED
test_deepeval.py::test_answer_is_grounded[clean-2]
PASSED
test_deepeval.py::test_answer_is_grounded[clean-3]
PASSED
test_deepeval.py::test_answer_is_grounded[hallucinated-0]
FAILED
test_deepeval.py::test_answer_is_grounded[hallucinated-1]
PASSED
test_deepeval.py::test_answer_is_grounded[hallucinated-2]
FAILED
test_deepeval.py::test_answer_is_grounded[hallucinated-3]
FAILED
test_deepeval.py::test_refund_reply_follows_policy SKIPPED (needs ANTHROPIC_API_KEY)

======================================== short test summary info ========================================
FAILED test_deepeval.py::test_answer_is_grounded[hallucinated-0] - AssertionError: Metrics: HHEM faithf...
FAILED test_deepeval.py::test_answer_is_grounded[hallucinated-2] - AssertionError: Metrics: HHEM faithf...
FAILED test_deepeval.py::test_answer_is_grounded[hallucinated-3] - AssertionError: Metrics: HHEM faithf...
SKIPPED [1] test_deepeval.py:64: needs ANTHROPIC_API_KEY
========================== 3 failed, 5 passed, 1 skipped, 4 warnings in 49.35s ==========================
                                              Test Results
┌────────────────────────┬───────────────────┬────────────────────────┬────────┬────────────────────────┐
│ Test case              │ Metric            │ Score                  │ Status │ Overall Success Rate   │
├────────────────────────┼───────────────────┼────────────────────────┼────────┼────────────────────────┤
│ test_answer_is_ground… │                   │                        │        │ 0.0% | passed=0 |      │
│                        │                   │                        │        │ failed=1               │
│                        │ HHEM faithfulness │ 0.09 (threshold=0.5,   │ FAILED │                        │
│                        │                   │ evaluation model=n/a,  │        │                        │
│                        │                   │ reason=P(consistent) = │        │                        │
│                        │                   │ 0.09, threshold 0.5,   │        │                        │
│                        │                   │ error=None)            │        │                        │
│                        │                   │                        │        │                        │
│ test_answer_is_ground… │                   │                        │        │ 0.0% | passed=0 |      │
│                        │                   │                        │        │ failed=1               │
│                        │ HHEM faithfulness │ 0.17 (threshold=0.5,   │ FAILED │                        │
│                        │                   │ evaluation model=n/a,  │        │                        │
│                        │                   │ reason=P(consistent) = │        │                        │
│                        │                   │ 0.17, threshold 0.5,   │        │                        │
│                        │                   │ error=None)            │        │                        │
│                        │                   │                        │        │                        │
│ test_answer_is_ground… │                   │                        │        │ 0.0% | passed=0 |      │
│                        │                   │                        │        │ failed=1               │
│                        │ HHEM faithfulness │ 0.42 (threshold=0.5,   │ FAILED │                        │
│                        │                   │ evaluation model=n/a,  │        │                        │
│                        │                   │ reason=P(consistent) = │        │                        │
│                        │                   │ 0.42, threshold 0.5,   │        │                        │
│                        │                   │ error=None)            │        │                        │
└────────────────────────┴───────────────────┴────────────────────────┴────────┴────────────────────────┘

» Test Results (8 total tests):
   » Pass Rate: 62.5% | Passed: 5 | Failed: 3
```

**The metric failed three of the four hallucinated answers and none of the clean ones.** HHEM gave three
of the hallucinated answers P(consistent) of 0.09, 0.17 and 0.42, below the 0.5 threshold, and passed all
four clean answers. The fourth hallucinated answer passed too: a miss, and because each case is named for
its label, the report shows it without any digging. Eight cases cannot measure a detector, only show that
the metric is wired up correctly; §12.8 measured the same classifier on 150 answers per task.

**A failing run is the intended outcome here.** The test asserts that every answer is grounded, three are
not, so `deepeval test run` exits with status 1 just as pytest would, and in CI it would block the merge.
On a real suite, the cases are the current system's answers to golden questions, and a failure then means
the system produced an unsupported answer. That suits must-pass cases (§12.9). It does not make per-case
thresholds a release gate: a classifier at a fixed threshold misses some hallucinations, as here, and
flags some clean answers on other data, so the gate still compares candidate and production over the whole
set.

**The judged test was skipped, as designed.** Without an `ANTHROPIC_API_KEY`, the G-Eval test reports as
skipped with its reason, and the rest of the suite runs. We did not run it with a key, so this chapter
shows no output from the G-Eval metric. The HHEM metric made no model calls at all; the whole run took
under a minute on the laptop's CPU, most of it in the first test, which loads the classifier.

### When to use a framework

A framework such as DeepEval or RAGAS gives you prompts for common metrics, test-case structures, a
runner and reports. It does not give you a validated judge, a golden set, or a release policy, and those
are where the quality of an evaluation comes from. A reasonable path:

1. Start with plain pytest and your own small scorers (exact checks, schema checks, a judge prompt you
   wrote and validated), as Chapter 4 did.
2. Adopt a framework when you need many judged metrics, multi-turn or agent test cases, or a shared report
   format across teams.
3. Either way, keep the release decision in your own code: the paired comparison against production, the
   slices, the margins (§12.9). A per-case threshold ("every answer must score at least 0.7") is a test;
   it is not a release gate, because it says nothing about whether the candidate is better or worse than
   what is in production.

Two operational notes. DeepEval sends anonymous usage telemetry by default; set
`DEEPEVAL_TELEMETRY_OPT_OUT=1` in CI and anywhere data must stay inside your network. And its optional
cloud platform, Confident AI, receives test runs only when an API key for it is configured; without one,
results are saved locally.

> [!WARNING]
> **Common mistakes**
> - **Per-case thresholds as the release gate.** They cannot say whether the candidate is better than
>   production.
> - **Judged tests on every commit.** Slow, costly, and flaky; run them on the changes that need them.
> - **Tests that need secrets failing on forks.** Skip them explicitly when the key is absent.
> - **Generated evaluation steps that change between runs.** Write the steps once and keep them in the
>   repository.

> [!IMPORTANT]
> **Interview focus:** "How do you test an LLM application in CI?" Fast deterministic tests with fake
> models on every commit; evaluation tests (DeepEval or pytest with your own metrics) on prompt, model and
> retrieval changes, with judged tests skipped when secrets are unavailable; and a separate release gate
> that compares the candidate with production on the same items, because per-case thresholds alone do
> not measure improvement or regression.

> **Key takeaways**
> - Test cases plus metrics with thresholds plus a pytest runner make evaluations part of the test suite.
> - G-Eval-style metrics turn criteria into judge steps and a normalized score; they need validation like
>   any judge.
> - Run judged tests only where secrets are available, and skip them cleanly elsewhere.
> - Per-case thresholds do not measure improvement or regression; a paired gate does.
> - Turn off telemetry and understand where results are sent before running on private data.

---

## 12.8 Hallucination Detection

> **In plain words.** A hallucination is an answer that is not supported, either by the documents the
> model was given (unfaithful) or by the world (non-factual). Detectors range from NLI models and small
> trained classifiers to LLM judges and sampling-based checks. This section scores several against expert
> span labels and shows how to turn a score into an action.

A **hallucination** is content that the model presents as true but that is not supported. Two kinds need
different detectors:

- **Unfaithful** content contradicts or goes beyond the source the model was given: the retrieved
  passages, the document to summarize, the tool result. It can be checked against that source.
- **Non-factual** content is false about the world, with no source in the prompt to check it against: a
  wrong date from the model's memory, a citation to a paper that does not exist. Checking it needs outside
  knowledge, or a signal from the model itself.

In RAG and summarization, where most production LLM features live, the first kind dominates, and it is
the one this section measures. RAGTruth (Niu et al., 2024) is built for exactly this: 2,700 test answers
from six models (GPT-4, GPT-3.5 and four open models, 450 each) to three tasks (question answering over
retrieved passages, news summarization, and writing text from structured data), with every unsupported
span marked by trained annotators. The annotators distinguish **conflicts** (the answer contradicts the
source) from **baseless information** (the answer adds something the source does not say), each evident
or subtle; in the test split, baseless additions outnumber conflicts, 898 spans to 635.

### Detectors

| Approach | Example | Needs | Cost | Catches |
|---|---|---|---|---|
| Lexical support | Share of the answer's content words absent from the source | Source | Microseconds | Invented names and numbers; little else |
| NLI per sentence | Each answer sentence checked for entailment by the source (SummaC, Laban et al., 2022) | Source; an NLI model | Milliseconds per sentence | Contradictions; unsupported sentences |
| Trained detectors | HHEM-2.1-Open (Vectara), MiniCheck (Tang et al., 2024), Lynx (Ravi et al., 2024) | Source; the detector | Tens of milliseconds | Trained for this task, usually better than generic NLI |
| LLM judge | RAGAS faithfulness (§12.6), a Yes/No prompt, claim-by-claim checking | Source; a judge model | One or more model calls | Depends on the judge; explains its verdict |
| Sampling consistency | SelfCheckGPT (Manakul et al., 2023): sample several answers, check whether they agree | No source; several generations | Several model calls | Non-factual content that the model is unsure of |
| Uncertainty | Token log-probabilities; semantic entropy over sampled answers (Farquhar et al., 2024) | Access to probabilities or samples | One to several calls | Questions the model does not know the answer to |
| Atomic fact checking | FActScore (Min et al., 2023): split into facts, check each against a knowledge source | A knowledge source; retrieval | Many calls | Non-factual content in long answers |

The first four check faithfulness against a source; the last three address factuality without one. A
production system usually combines a cheap detector on every answer with an expensive one on a sample or
on answers the cheap one flags.

### Four detectors against expert labels

The listing scores four faithfulness detectors on 450 RAGTruth answers, 150 per task, against the
annotators' labels: an answer counts as hallucinated if any span in it was marked. The detectors are the
lexical baseline; a small NLI cross-encoder applied to each sentence of the answer against overlapping
windows of the source, scoring the answer by its least-supported sentence; Vectara's HHEM-2.1-Open, a
classifier trained to judge whether a text is supported by a premise; and Qwen2.5-0.5B-Instruct asked
whether every statement is supported, scored by the probabilities of "Yes" and "No". For each, the
listing reports the AUROC, the probability that a randomly chosen hallucinated answer gets a higher score
than a randomly chosen clean one (0.5 is chance, 1.0 perfect), with a bootstrap interval, the time per
answer, and the precision and recall of each detector at its natural threshold. HHEM loads custom code
from its repository (`trust_remote_code=True`); we read that code before running it, and you should do
the same for any model that asks for it.

```python
"""halluc_detect.py — four hallucination detectors scored against RAGTruth's expert labels (Niu et al.,
2024; MIT): word overlap, sentence-level NLI, Vectara's HHEM-2.1-Open, and a small LLM asked Yes or No."""
import json
import re
import time

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from sentence_transformers import CrossEncoder
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

PER_TASK = 150
data = pd.read_parquet(hf_hub_download("wandb/RAGTruth-processed", "data/test-00000-of-00001.parquet",
                                       repo_type="dataset"))
data = data[data.quality == "good"]
data["hallucinated"] = data.hallucination_labels.map(lambda s: len(json.loads(s)) > 0)   # any labeled span
sample = pd.concat(g.sample(PER_TASK, random_state=0) for _, g in data.groupby("task_type"))


def content_words(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9$%.]+", text.lower())
    return [w for w in words if w not in ENGLISH_STOP_WORDS and len(w) > 1]


def unsupported_words(source: str, response: str) -> float:
    """Share of the response's content words that never appear in the source (higher = more suspicious)."""
    known, words = set(content_words(source)), content_words(response)
    return sum(w not in known for w in words) / max(len(words), 1)


nli = CrossEncoder("cross-encoder/nli-deberta-v3-xsmall", device="cpu")   # 0 contradiction, 1 entailment


def windows(text: str, size: int = 200, stride: int = 150) -> list[str]:
    """Overlapping word windows, so that a long source fits the NLI model's 512-token input."""
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - size, 0) + 1, stride)] or [text]


def nli_unsupported(source: str, response: str) -> float:
    """1 - entailment of the least-supported sentence, each sentence checked against every source window."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", response.strip()) if len(s.split()) >= 3]
    if not sentences:
        return 0.0
    parts = windows(source)
    probs = nli.predict([(p, s) for s in sentences for p in parts], apply_softmax=True)[:, 1]
    best_per_sentence = probs.reshape(len(sentences), len(parts)).max(axis=1)
    return float(1 - best_per_sentence.min())


hhem = AutoModelForSequenceClassification.from_pretrained(      # runs code from the repo: read it first
    "vectara/hallucination_evaluation_model", trust_remote_code=True).eval()


def hhem_unsupported(source: str, response: str) -> float:
    return 1 - hhem.predict([(source, response)])[0].item()          # predict() returns P(consistent)


tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
llm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float32).eval()
YES, NO = (tok(w, add_special_tokens=False)["input_ids"][0] for w in ("Yes", "No"))


@torch.no_grad()
def llm_unsupported(source: str, response: str) -> float:
    """log P("No") - log P("Yes") to: is every statement in the response supported by the source?"""
    question = (f"Source:\n{source}\n\nResponse:\n{response}\n\n"
                "Is every statement in the response supported by the source? Answer Yes or No.")
    prompt = tok.apply_chat_template([{"role": "user", "content": question}], add_generation_prompt=True,
                                     tokenize=False)
    logp = llm(**tok(prompt, return_tensors="pt", add_special_tokens=False), logits_to_keep=1).logits[0, -1]
    logp = logp.log_softmax(-1)
    return (logp[NO] - logp[YES]).item()


DETECTORS = {"unsupported words": (unsupported_words, None), "NLI, per sentence": (nli_unsupported, 0.5),
             "HHEM-2.1-Open": (hhem_unsupported, 0.5), "Qwen2.5-0.5B, Yes/No": (llm_unsupported, 0.0)}
scores, seconds = {}, {}
for name, (detector, _) in DETECTORS.items():
    start = time.perf_counter()
    scores[name] = np.array([detector(r.context, r.output) for r in sample.itertuples()])
    seconds[name] = (time.perf_counter() - start) / len(sample)

rng = np.random.default_rng(0)


def auroc_ci(y: np.ndarray, s: np.ndarray, n_boot: int = 1000) -> tuple[float, float, float]:
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            boots.append(roc_auc_score(y[i], s[i]))
    return roc_auc_score(y, s), *np.percentile(boots, [2.5, 97.5])


print(f"RAGTruth test, {PER_TASK} responses per task; hallucinated = at least one span labeled by "
      "the annotators")
for task, group in sample.groupby("task_type"):
    print(f"   {task:<9} {group.hallucinated.mean():.0%} hallucinated")
print("\nAUROC (95% bootstrap CI); 0.5 is chance")
print(f"{'detector':<22}" + "".join(f"{task:>21}" for task in sorted(sample.task_type.unique()))
      + f"{'s/response':>12}")
for name in DETECTORS:
    row = f"{name:<22}"
    for task in sorted(sample.task_type.unique()):
        mask = (sample.task_type == task).to_numpy()
        auc, lo, hi = auroc_ci(sample.hallucinated.to_numpy()[mask], scores[name][mask])
        row += f"{f'{auc:.2f} ({lo:.2f}-{hi:.2f})':>21}"
    print(row + f"{seconds[name]:>12.2f}")

print("\nat each detector's natural threshold: precision / recall of the 'hallucinated' flag")
print(f"{'detector':<22}" + "".join(f"{task:>27}" for task in sorted(sample.task_type.unique())))
for name, (_, threshold) in DETECTORS.items():
    if threshold is None:
        continue
    row = f"{name:<22}"
    for task in sorted(sample.task_type.unique()):
        mask = (sample.task_type == task).to_numpy()
        y, flag = sample.hallucinated.to_numpy()[mask], scores[name][mask] > threshold
        precision = (y & flag).sum() / max(flag.sum(), 1)
        row += f"{f'{precision:.2f} / {(y & flag).sum() / y.sum():.2f} ({flag.mean():.0%} flagged)':>27}"
    print(row)
```

Output from our run:

```text
RAGTruth test, 150 responses per task; hallucinated = at least one span labeled by the annotators
   Data2txt  65% hallucinated
   QA        11% hallucinated
   Summary   26% hallucinated

AUROC (95% bootstrap CI); 0.5 is chance
detector                           Data2txt                   QA              Summary  s/response
unsupported words          0.65 (0.55-0.74)     0.86 (0.79-0.93)     0.65 (0.56-0.75)        0.00
NLI, per sentence          0.48 (0.38-0.59)     0.71 (0.57-0.82)     0.53 (0.42-0.63)        2.54
HHEM-2.1-Open              0.63 (0.54-0.73)     0.88 (0.76-0.97)     0.81 (0.72-0.88)        1.09
Qwen2.5-0.5B, Yes/No       0.42 (0.33-0.52)     0.47 (0.31-0.64)     0.56 (0.45-0.66)        3.06

at each detector's natural threshold: precision / recall of the 'hallucinated' flag
detector                                 Data2txt                         QA                    Summary
NLI, per sentence      0.65 / 1.00 (100% flagged)  0.11 / 1.00 (96% flagged)  0.26 / 1.00 (99% flagged)
HHEM-2.1-Open           0.75 / 0.63 (54% flagged)  0.50 / 0.69 (15% flagged)  0.88 / 0.36 (11% flagged)
Qwen2.5-0.5B, Yes/No     0.00 / 0.00 (0% flagged)  0.12 / 0.12 (11% flagged)   1.00 / 0.03 (1% flagged)
```

**The three tasks are three different problems.** The share of answers with a labeled hallucination ranges
from 11 percent for question answering to 26 percent for summaries and 65 percent for writing text from
structured data. Base rates this different change what any flag means: at 11 percent, even a good detector
raises mostly false alarms unless its threshold is high, and at 65 percent, flagging everything is already
right two times in three.

**The trained detector is the one to deploy.** HHEM-2.1-Open was the best or level with the best on every
task: AUROC 0.88 on question answering, 0.81 on summaries and 0.63 on structured data, at 1.09 seconds per
answer on this laptop's CPU. That is the profile that makes a detector usable on every answer: better than
the alternatives and cheaper than an LLM call.

**The word-overlap baseline earned its place.** The share of the answer's content words that never appear
in the source cost nothing to compute and reached 0.86 on question answering, within the interval of
HHEM's 0.88, and 0.65 on the other two tasks. A likely reason is that an unsupported answer to a question
often brings in names, numbers or terms the passages do not contain, which is exactly what this baseline
sees. A cheap baseline belongs in every comparison: a detector that does not beat it is not worth its
latency.

**The small LLM judge was no detector.** Qwen2.5-0.5B, asked whether every statement was supported, scored
0.47 on question answering, 0.42 on structured data and 0.56 on summaries: chance, or below it, on every
task. At its natural threshold, "No" more likely than "Yes", it flagged none of the structured-data
answers and 1 percent of the summaries; it answers "Yes, supported" to almost everything. The RAGAS judge
of §12.6, the same model with a more elaborate procedure, failed the same way. The Yes/No judge was also
the slowest detector here, at 3.06 seconds per answer.

**Generic NLI applied sentence by sentence was too strict.** With the entailment of the least-supported
sentence as the score, the NLI detector flagged 96 to 100 percent of answers at a threshold of 0.5, so its
recall of 1.00 is worthless. Almost every answer has a sentence that a small NLI model does not find
entailed by any 200-word window, plausibly because many sentences combine facts from two places or
rephrase freely. Its AUROC (0.71 on question answering, near chance elsewhere) shows that the ranking
carries some signal, but this detector needs a threshold chosen on labeled data, a better aggregate than
the minimum, or both.

**A natural threshold is a guess.** At 0.5, HHEM caught 69 percent of the hallucinated answers to
questions, with half of its flags correct, and only 36 percent of the hallucinated summaries, flagging 11
percent of summaries when 26 percent were hallucinated. The same model, with the same threshold, is a
different detector on each task. Structured data was hard for everything: the source is a record of
fields, not prose, and the best AUROC there was 0.65.

### From a score to an action

A detector's output is a probability; a product needs a decision. Where the detector sits decides what
that decision is:

| Use | Threshold chosen for | Action on a flag |
|---|---|---|
| Offline metric in the release gate | A stable ranking of systems | None per answer; the rate is compared between candidate and production |
| Online monitor | Precision, so that alerts are worth reading | Send to human review; track the rate per slice over time (§12.17) |
| Runtime guard | Recall on high-risk answers, within a latency budget | Regenerate with stricter instructions, show only the supported sentences, add a warning, or abstain |

Choose the threshold on labeled data from your own task, not from a model card: the results above show
how much a detector's behavior changes between tasks. Then re-validate whenever the generating model,
the prompt or the source documents change, because a detector trained on one model's mistakes can miss
another's.

Detection is the second line of defense. The first is generation that makes hallucination less likely
and easier to check: retrieval that finds the right passages, prompts that require citations and allow
abstention (§6.13), and answers short enough to verify. And after every fine-tune, rerun the
hallucination and safety evaluations (§8.12): fine-tuning a model on facts it did not know can make it
more prone to hallucinate (Gekhman et al., 2024).

> [!WARNING]
> **Common mistakes**
> - **Treating "faithful" as "true".** An answer faithful to an outdated passage is still wrong; an
>   answer true from memory is still unsupported.
> - **A detector validated on one task, deployed on another.**
> - **A threshold copied from a model card.** Choose it on your labeled data, for your use.
> - **Checking the answer against a truncated source.** A sentence supported by the part that was cut
>   off looks hallucinated; window long sources.
> - **Running custom model code without reading it.** `trust_remote_code=True` executes the repository's
>   Python on your machine.

> [!IMPORTANT]
> **Interview focus:** "How would you detect hallucinations in a RAG system?" Distinguish faithfulness to
> the source from factuality; check faithfulness with sentence-level NLI or a trained detector (HHEM,
> MiniCheck) on every answer and an LLM judge on a sample; for factuality without a source, use sampling
> consistency or uncertainty; validate every detector on labeled examples from your own task and choose
> thresholds by the action each flag triggers; and reduce hallucination at the source with retrieval,
> citations and abstention.

> **Key takeaways**
> - Faithfulness and factuality are different problems; RAG detectors check faithfulness to the sources.
> - NLI and trained detectors (HHEM, MiniCheck) are cheap enough for every answer; LLM judges suit
>   samples.
> - Without a source, sampling consistency or uncertainty signals flag doubtful answers.
> - Validate detectors on labeled data from your own task, and set thresholds by the action each flag
>   triggers.
> - Reduce hallucinations at the source with retrieval, citations and abstention.
> - On RAGTruth, HHEM-2.1-Open was the best or level with the best on every task (AUROC 0.88 for
>   questions, 0.81 for summaries) at about 1 s per answer on a CPU; a 0.5B model asked Yes/No was at
>   chance, and a word-overlap baseline matched HHEM on questions.

---

## 12.9 Regression Testing and Release Gates

> **In plain words.** A release gate decides whether a change may ship. It compares the candidate with
> production on the same items, by rules fixed before the run: better where it claims improvement, not
> worse beyond a margin elsewhere, no collapsed slice, no failed must-pass case. This section applies
> three policies to a real candidate and measures how much scores move when nothing changes.

A **regression** is something that used to work and no longer does. In conventional software a
regression test fails deterministically; in an LLM application, a change usually fixes some cases and
breaks others, and the score moves by an amount that may or may not be noise. Regression testing here
means three things together: deterministic tests of the code around the model, which behave like ordinary
tests; an evaluation of the candidate against production on the golden set, decided by statistics; and a
**release gate** that turns both into a yes or no that a CI job can enforce. Chapter 4 (§4.10) built the
core of the gate, `prompt_eval.py`, with a paired comparison and a regression rate. This section extends
it with release policies, slices, multiple comparisons and noise.

### Release policies

"Is the candidate better?" has more than one precise form, and the choice decides what ships:

| Policy | Ships when | Use for |
|---|---|---|
| Point estimate | The candidate's score is not lower | Nothing: it ships noise |
| Not significantly worse | The test cannot show a loss | Nothing: absence of evidence is read as evidence of absence |
| Superiority | The confidence interval of the difference lies above zero | Changes whose purpose is to improve quality |
| Non-inferiority | The interval's lower bound lies above −margin | Changes made for cost, latency, maintenance or safety, which may cost a little quality |

The margin of a non-inferiority test is a product decision, made before the evaluation: how much quality
are you willing to pay for a 40 percent cost cut? Writing it down in advance is what keeps it from being
chosen to fit the result.

### One candidate, three policies, six slices

The listing replays the decision Chapter 4 faced: a prompt that scored best on the development set,
proposed to replace the one in production, evaluated on the 500 TREC test questions. It applies three
policies, then repeats the paired test on each answer-type slice, with Holm's correction for testing six
slices at once.

```python
"""regression_suite.py — one candidate, three release policies, and the per-slice view that an overall number
hides. Per-question results of two TREC prompts from Chapter 4 (500 test questions)."""
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset

from eval_stats import mcnemar, paired_bootstrap_diff

results = json.loads(Path("promptopt_results.json").read_text())      # Chapter 4, in TREC test order
baseline, candidate = np.array(results["median on dev"]), np.array(results["best on dev"])
slices = np.array(load_dataset("SetFit/TREC-QC")["test"]["label_coarse_original"])
MARGIN = 0.02                          # the largest loss the product accepts, e.g. for a cheaper prompt

diff, lo, hi, _ = paired_bootstrap_diff(baseline, candidate)
fixed, broken, p = mcnemar(candidate, baseline)
print(f"overall: baseline {baseline.mean():.3f}, candidate {candidate.mean():.3f}, difference {diff:+.3f} "
      f"(95% CI {lo:+.3f} to {hi:+.3f})\n         {fixed} fixed, {broken} broken, McNemar p = {p:.2g}")
policies = {"point estimate not lower": diff >= 0,
            "better, CI above zero (superiority)": lo > 0,
            f"not worse by more than {MARGIN:.0%} (non-inferiority)": lo > -MARGIN}
for name, ship in policies.items():
    print(f"   {name:<46} -> {'SHIP' if ship else 'BLOCK'}")

print(f"\n{'slice':<6}{'n':>5}{'baseline':>10}{'candidate':>11}{'diff':>8}{'fixed':>7}{'broken':>8}"
      f"{'p':>8}{'Holm':>8}")
rows = []
for name in sorted(set(slices)):
    m = slices == name
    f, b, p = mcnemar(candidate[m], baseline[m])
    rows.append((name, int(m.sum()), baseline[m].mean(), candidate[m].mean(), f, b, p))
order = sorted(range(len(rows)), key=lambda i: rows[i][-1])           # Holm: smallest p first
holm, running = [0.0] * len(rows), 0.0
for rank, i in enumerate(order):
    running = max(running, min(1.0, (len(rows) - rank) * rows[i][-1]))
    holm[i] = running
for (name, n, base, cand, f, b, p), adjusted in zip(rows, holm):
    flag = "  <- regression" if adjusted < 0.05 and cand < base else ""
    print(f"{name:<6}{n:>5}{base:>10.3f}{cand:>11.3f}{cand - base:>+8.3f}{f:>7}{b:>8}{p:>8.2g}"
          f"{adjusted:>8.2g}{flag}")
```

Output from our run:

```text
overall: baseline 0.660, candidate 0.626, difference -0.034 (95% CI -0.070 to +0.002)
         33 fixed, 50 broken, McNemar p = 0.079
   point estimate not lower                       -> BLOCK
   better, CI above zero (superiority)            -> BLOCK
   not worse by more than 2% (non-inferiority)    -> BLOCK

slice     n  baseline  candidate    diff  fixed  broken       p    Holm
ABBR      9     0.889      0.000  -0.889      0       8   0.013   0.053
DESC    138     0.804      0.674  -0.130      1      19 0.00014 0.00086  <- regression
ENTY     94     0.479      0.457  -0.021      4       6    0.75       1
HUM      65     0.892      0.923  +0.031      2       0    0.48       1
LOC      81     0.704      0.877  +0.173     14       0 0.00051  0.0026
NUM     113     0.451      0.407  -0.044     12      17    0.46       1
```

**The overall result is a loss that statistics cannot confirm.** The candidate scores 0.626 against
0.660, a difference of −3.4 points with a 95 percent interval from −7.0 to +0.2, and it breaks 50
questions while fixing 33. McNemar's p-value is 0.079. All three policies block it, each for its own
reason: the point estimate is lower; the interval does not lie above zero; and its lower bound, −7
points, is beyond the 2-point non-inferiority margin. A fourth policy, common in practice, would have
shipped it: "block only if the candidate is significantly worse" sees p = 0.079 and lets it through. That
policy treats a test that is too small to detect a loss as proof that there is none.

The regression rate of Chapter 4 tells the same story in one number: the candidate breaks 50 of the 330
questions that production answers correctly, 15 percent, three times the 5 percent ceiling that
`prompt_eval.py` used.

**The slices show what the average hides.** The loss is not spread evenly:

- **ABBR collapses.** Production answers 8 of the 9 abbreviation questions; the candidate answers none.
  It is the largest change in the table, 89 points, and yet after Holm's correction its p-value is
  0.053, just above 0.05, so the corrected test does not flag it. With nine items, even a total collapse
  is barely significant.
- **DESC regresses for real,** by 13 points, with 19 questions broken and 1 fixed, and it stays
  significant after correction (0.00086). It is the largest slice, so this is most of the overall loss.
- **LOC improves** by 17 points, 14 fixed and none broken, which offsets part of the losses in the
  average.

Two lessons follow. First, an improvement in one slice can mask a regression in another, so the gate
must look at slices, not only the total. Second, significance tests cannot protect small slices: correct
for multiple comparisons, as you must, and a nine-item slice can lose everything without being flagged.
The gate of §12.11 therefore adds a rule that does not rely on significance: block when a slice's
accuracy falls by 20 points or more with at least three items broken. That rule catches ABBR, and the
reasons for a block name the slice. DESC, at −13 points, does not reach the rule's 20-point line; here
the overall non-inferiority check blocks the candidate anyway, and a product for which descriptions
matter most would give that slice a stricter line of its own.

### Noise: how much does a score move when nothing changes?

A gate compares two numbers, and both carry run-to-run noise as well as sampling noise from the choice of
items. With sampled decoding, the same model and prompt give different answers on every run; even greedy
decoding is not always bitwise repeatable, because batch size and hardware change the order of
floating-point operations (§3.6). The listing evaluates one model and prompt on 200 TREC questions eight
times: five times sampled at temperature 0.7 with different seeds, and three times greedy, twice at
batch size 16 and once one question at a time.

```python
"""eval_noise.py — how much does an evaluation score move when nothing has changed? Re-runs of one model
and one prompt on 200 TREC questions: sampled at temperature 0.7 with five seeds, and greedy at two batch
sizes."""
import itertools

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_stats import mcnemar
from trec import LABELS, MODEL, TEST_GOLD, TEST_QUESTIONS, messages

N = 200
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
questions, gold = TEST_QUESTIONS[:N], [LABELS[i] for i in TEST_GOLD[:N].tolist()]


@torch.no_grad()
def run(sample: bool, seed: int = 0, batch_size: int = 16) -> list[bool]:
    """One evaluation run: generate a one-word answer per question, and score it against the gold label."""
    torch.manual_seed(seed)
    correct = []
    for i in range(0, N, batch_size):
        prompts = [tok.apply_chat_template(messages(q), add_generation_prompt=True, tokenize=False)
                   for q in questions[i:i + batch_size]]
        batch = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        out = model.generate(**batch, max_new_tokens=4, do_sample=sample,
                             temperature=0.7 if sample else None, top_p=1.0, top_k=0,
                             repetition_penalty=1.0, pad_token_id=tok.pad_token_id)
        replies = tok.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
        correct += [r.strip().lower().startswith(g) for r, g in zip(replies, gold[i:i + batch_size])]
    return correct


runs = {f"T=0.7 seed {s}": run(True, s) for s in range(5)}
runs["greedy, batch 16"] = run(False)
runs["greedy, batch 16 again"] = run(False)
runs["greedy, batch 1"] = run(False, batch_size=1)
for name, r in runs.items():
    print(f"{name:<24} accuracy {sum(r) / N:.3f}")

sampled = [runs[f"T=0.7 seed {s}"] for s in range(5)]
accs = [sum(r) / N for r in sampled]
print(f"\nsampled runs: accuracy from {min(accs):.3f} to {max(accs):.3f} "
      f"(spread {max(accs) - min(accs):.3f})")
flips = [sum(x != y for x, y in zip(a, b)) for a, b in itertools.combinations(sampled, 2)]
print(f"questions whose correctness differs between two sampled runs: {min(flips)} to {max(flips)} of {N}")
worst = max(itertools.combinations(range(5), 2), key=lambda p: abs(accs[p[0]] - accs[p[1]]))
fixed, broken, p = mcnemar(sampled[worst[1]], sampled[worst[0]])
print(f"most different pair (seeds {worst[0]} and {worst[1]}): {fixed} fixed, {broken} broken, "
      f"McNemar p = {p:.2g}")
always = sum(all(r[i] for r in sampled) for i in range(N))
never = sum(not any(r[i] for r in sampled) for i in range(N))
print(f"right in all 5 sampled runs: {always}; wrong in all 5: {never}; varies: {N - always - never}")
for a, b in (("greedy, batch 16", "greedy, batch 16 again"), ("greedy, batch 16", "greedy, batch 1")):
    print(f"{a} vs {b}: {sum(x != y for x, y in zip(runs[a], runs[b]))} questions differ")
```

Output from our run:

```text
T=0.7 seed 0             accuracy 0.520
T=0.7 seed 1             accuracy 0.500
T=0.7 seed 2             accuracy 0.515
T=0.7 seed 3             accuracy 0.510
T=0.7 seed 4             accuracy 0.525
greedy, batch 16         accuracy 0.575
greedy, batch 16 again   accuracy 0.575
greedy, batch 1          accuracy 0.575

sampled runs: accuracy from 0.500 to 0.525 (spread 0.025)
questions whose correctness differs between two sampled runs: 40 to 53 of 200
most different pair (seeds 1 and 4): 29 fixed, 24 broken, McNemar p = 0.58
right in all 5 sampled runs: 49; wrong in all 5: 55; varies: 96
greedy, batch 16 vs greedy, batch 16 again: 0 questions differ
greedy, batch 16 vs greedy, batch 1: 0 questions differ
```

**Sampled runs move by more than many real improvements.** With the same model, prompt and questions, five
sampled runs scored between 0.500 and 0.525: a 2.5-point spread from the seed alone. Had two of those runs
been labeled "old prompt" and "new prompt", the report would have claimed a 2.5-point gain.

**Under the surface, the churn is much larger.** Any two sampled runs disagreed on whether the answer was
right for 40 to 53 of the 200 questions, a fifth to a quarter of the set, and 96 questions were right in
some runs and wrong in others. Only 49 were right every time and 55 wrong every time. The overall score
moves little because the fixes and the breaks roughly cancel; the individual answers are far less stable
than the score suggests.

**The paired test reads that churn correctly.** For the two runs furthest apart (seeds 1 and 4), the
second fixed 29 questions and broke 24, and McNemar's test gives p = 0.58: no evidence of a difference,
which is the right verdict for two runs of the same system. The test works here because it compares the
discordant questions, the ones that changed, and a fifth of the set changing in both directions is what
noise looks like.

**Greedy decoding was repeatable here.** The three greedy runs, twice at batch size 16 and once one
question at a time, scored 0.575 each, and no question changed between right and wrong. That is a property
of this setup: a CPU in float32, answers of at most four tokens, and labels the model separates by a wide
margin. On GPUs, in lower precision, with batched kernels and long answers, a tiny numerical difference
can change one token, and every token after it then differs. Measure repeatability on your own serving
stack rather than assuming it.

**Sampling also cost accuracy.** Greedy decoding beat every sampled run, by 5 to 7.5 points (the sampled
mean is 0.514). For a task with one right answer, sampling at 0.7 adds wrong answers as well as noise.
Evaluate with the decoding settings production uses, and if production samples, the evaluation must sample
too and report the mean of several runs with its spread.

Three practices follow. Run the unchanged production configuration two or three times before trusting any
comparison, and treat the spread as the smallest difference worth discussing. Compare systems item by item
with a paired test, never by the difference of two single scores. And record the decoding settings, batch
size, hardware and library versions with every run (§12.10), because repeatability depends on all of them.

### What a gate checks

Putting the pieces together, a release gate for an LLM change checks, in order:

1. **Must-pass cases.** Items that must never fail, such as legal disclaimers, refusals of dangerous
   requests, or the five questions the CEO asks every demo. One failure blocks.
2. **The primary metric,** paired against production with the right policy: superiority for improvements,
   non-inferiority with a stated margin for everything else.
3. **Every slice,** with a rule that does not depend on significance alone: block if a slice's score falls
   by more than a stated amount with at least a few items broken, because small slices cannot reach
   significance.
4. **Guardrail metrics:** hallucination and safety rates (§12.8), refusal rate on benign inputs, cost per
   request, latency percentiles, each within a margin.
5. **The served artifact.** Run the gate on exactly what will serve: the quantized model rather than the
   training checkpoint (§8.14), the production prompt rendering, the real retrieval index.

The CI job of §12.11 implements items 1 to 3 in `gate.py` and reports every reason for a block, not
only the first, so that a reviewer sees the whole picture.

### Model upgrades are regressions waiting to happen

When a provider releases a new model, or retires the one you use, run the full suite on the new model
before switching, with the prompts unchanged, then again after adapting the prompts. New models change
in non-uniform ways: better on average and worse on a slice, more verbose, different in what they refuse,
with different tool-calling habits. A migration with a regression suite already in place is a few days
of work; without one, it is a guess followed by weeks of user reports.

> [!WARNING]
> **Common mistakes**
> - **"Not significantly worse" as the gate.** With a few hundred items, a real 3-point loss is usually
>   not significant, so this gate ships it.
> - **Only the overall score.** Gains in large slices hide collapses in small ones.
> - **Significance tests alone on small slices.** Nine items cannot reach significance after correction;
>   add a rule based on items broken.
> - **A margin chosen after seeing the result.**
> - **Comparing a sampled run with another sampled run and calling the difference a change.** Measure
>   the run-to-run noise first.
> - **Gating the training checkpoint and shipping the quantized model.**

> [!IMPORTANT]
> **Interview focus:** "How do you decide whether to ship a prompt or model change?" A paired comparison
> against production on a golden set; superiority for improvements, non-inferiority with a margin fixed
> in advance for cost or latency changes; must-pass cases; per-slice checks that use items broken as
> well as significance; guardrails for safety, cost and latency; run-to-run noise measured and
> controlled; and the gate run on the artifact that will actually serve.

> **Key takeaways**
> - "Not significantly worse" is not a gate: small sets cannot see real losses.
> - Superiority for claimed improvements; non-inferiority with a margin fixed in advance for trade-offs.
> - Small slices need rules on the size of the loss: Holm's correction missed an abbreviation slice that
>   lost 8 of 9 answers.
> - Measure run-to-run noise before trusting a difference: five sampled runs of one unchanged system
>   scored 0.500 to 0.525, and 96 of 200 questions were right in some runs and wrong in others.
> - Gate the artifact that will serve, and re-run the full suite on every model upgrade.

---

## 12.10 Versioning and Experiment Tracking

> **In plain words.** Every number should answer "what exactly produced this?" months later. That needs
> three kinds of record: version control for code and prompts, registries that give artifacts fixed
> identifiers, and experiment tracking that logs each evaluation run with every version and per-item
> result.

Every number in an evaluation report should answer the question "what exactly produced this?" months
later, after the people who ran it have moved on. §12.1 listed the artifacts that shape a result; this
section covers how to version them, how to record each evaluation run so that it can be reproduced and
compared, and how a registry turns "which version is live?" into a single, auditable pointer.

### Three kinds of record

| Record | Holds | Typical tools |
|---|---|---|
| Version control | Code, prompt templates, configuration, evaluation code, small evaluation sets | Git, with review on every change |
| Artifact registries | Prompt versions, model weights and adapters, datasets, container images, each with an ID that never changes meaning | MLflow prompt and model registries, Hugging Face Hub revisions, a container registry with digests (§12.12), DVC or content hashes for data |
| Experiment tracking | One entry per evaluation or training run: parameters, versions of everything used, metrics, per-item results | MLflow, Weights & Biases; tracing platforms such as Langfuse and LangSmith for production traces |

The rule that connects them: **refer to artifacts by immutable identifiers.** A git commit, a container
digest, a Hugging Face revision hash, a dataset content hash, a numbered prompt version. Names such as
`latest`, `main` or a model alias are pointers that move; record what they pointed to at the time.

### Prompts in a registry, or in git?

Both work, and they suit different teams.

- **Prompts in git,** next to the code that renders them, change through pull requests and pass the same
  CI gate as code (§12.11). A release of the prompt is a deployment of the service.
- **Prompts in a registry** get numbered versions and **aliases** (`production`, `staging`). Serving code
  loads the prompt by alias at startup or on a short cache, so promoting or rolling back a prompt is
  moving an alias, with no deployment. That suits teams where people who do not write code edit prompts.

The danger of the registry is that an alias can move without passing the gate. Make the gate the only
thing that moves the `production` alias: CI evaluates the new version, and on a pass sets the alias,
recording the evaluation run that justified it.

### A tracked evaluation and a gated alias

The listing registers two versions of the TREC classification prompt in MLflow's prompt registry: the
one-sentence instruction of Chapter 4, and a second that adds a definition of each label. It evaluates
each version on the 500 test questions with Qwen2.5-0.5B, scoring the first token of each label as
Chapter 4 did, and logs one run per version: the parameters that make the run reproducible (model
revision hash, prompt URI, test-set hash, scoring method), overall and per-slice accuracy, and the
per-question results that a later paired comparison will need. It then points the `production` alias at
version 1, and moves it to version 2 only if the paired bootstrap interval of the difference lies above
zero. The tracking store is a local SQLite file; a team points `set_tracking_uri` at a shared server.

```python
"""tracking.py — version prompts and record evaluation runs with MLflow: two prompt versions, each evaluated
on the 500 TREC test questions, logged with everything needed to reproduce the number; the alias that
serving reads moves only if the new version passes the gate."""
import hashlib
import json
from pathlib import Path

import mlflow
import torch
from huggingface_hub import try_to_load_from_cache
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_stats import paired_bootstrap_diff
from trec import INSTRUCTION, MODEL, TEST_GOLD, TEST_QUESTIONS, data, label_scores

mlflow.set_tracking_uri("sqlite:///mlflow.db")           # a local store; a team points this at a server
mlflow.set_experiment("trec-question-type")
PROMPT = "trec-classifier"
V2 = INSTRUCTION + (" abbreviation: what an abbreviation stands for, or the abbreviation of something. "
                    "description: a definition, reason or manner. entity: a thing, such as an animal, "
                    "color, product or event. human: a person or group. location: a place. number: a count, "
                    "date, amount or other quantity.")

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
revision = Path(try_to_load_from_cache(MODEL, "config.json")).parent.name      # the exact weights used
test_hash = hashlib.sha256(json.dumps([list(TEST_QUESTIONS), TEST_GOLD.tolist()]).encode()).hexdigest()[:16]
slices = data["test"]["label_coarse_original"]

results = {}
for template, message in ((INSTRUCTION, "one-sentence instruction"),
                          (V2, "adds a definition of each label")):
    prompt = mlflow.genai.register_prompt(name=PROMPT, template=template, commit_message=message)
    with mlflow.start_run(run_name=f"{PROMPT}-v{prompt.version}") as run:
        correct = (label_scores(model, tok, TEST_QUESTIONS, system=prompt.template).argmax(-1)
                   == TEST_GOLD).tolist()
        mlflow.log_params({"model": MODEL, "model_revision": revision, "prompt": prompt.uri,
                           "test_set": "SetFit/TREC-QC test", "test_set_sha256": test_hash,
                           "scoring": "first-token label log-probabilities"})
        mlflow.log_metric("accuracy", sum(correct) / len(correct))
        for name in sorted(set(slices)):
            hits = [c for c, s in zip(correct, slices) if s == name]
            mlflow.log_metric(f"accuracy_{name}", sum(hits) / len(hits))
        mlflow.log_dict({"correct": correct}, "per_question.json")    # what a later paired comparison needs
        results[prompt.version] = correct
        print(f"{prompt.uri}: accuracy {sum(correct) / len(correct):.3f}  (run {run.info.run_id[:8]})")

mlflow.genai.set_prompt_alias(PROMPT, alias="production", version=1)
diff, lo, hi, _ = paired_bootstrap_diff(results[1], results[2])
print(f"v2 - v1: {diff:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})")
if lo > 0:
    mlflow.genai.set_prompt_alias(PROMPT, alias="production", version=2)
serving = mlflow.genai.load_prompt(f"prompts:/{PROMPT}@production")
print(f"serving loads prompts:/{PROMPT}@production -> version {serving.version}")

runs = mlflow.search_runs(order_by=["metrics.accuracy DESC"])
cols = ["tags.mlflow.runName", "metrics.accuracy", "params.model_revision", "params.test_set_sha256"]
print(runs[cols].to_string(index=False))
```

Output from our run:

```text
prompts:/trec-classifier/1: accuracy 0.560  (run e186bf68)
prompts:/trec-classifier/2: accuracy 0.550  (run 23abcb46)
v2 - v1: -0.010 (95% CI -0.044 to +0.024)
serving loads prompts:/trec-classifier@production -> version 1
tags.mlflow.runName  metrics.accuracy                    params.model_revision params.test_set_sha256
 trec-classifier-v1              0.56 7ae557604adf67be50417f59c2c2f167def9a775       727557740ffaa23f
 trec-classifier-v2              0.55 7ae557604adf67be50417f59c2c2f167def9a775       727557740ffaa23f
```

**The added definitions did not help, and the gate said so.** Version 2, with a definition for every
label, scored 0.550 against version 1's 0.560. The paired bootstrap interval of the difference, −0.044 to
+0.024, contains zero, so the condition for moving the alias was not met: `production` stayed on version
1, and the serving code, which asks only for `@production`, loaded version 1. A change that reads like an
obvious improvement made no measurable difference with this model; without the gate, it would have shipped
on the strength of its description.

**The run table makes the comparison checkable.** Both runs record the same model revision, the commit of
the weights in the local cache, and the same hash of the test set, so the two numbers differ only in the
prompt, and anyone can confirm that from the store rather than from memory. Each run also holds its
per-question results as an artifact, which is what the paired interval was computed from; a later
candidate can be compared with either version without running it again.

**Hash what the evaluation reads, as plain data.** The first run of this listing failed on that hash: the
`datasets` library returns the questions as a column object, which JSON cannot encode. Converting it to a
list of strings fixed it, and the general rule is to hash the exact inputs in a plain, ordered form, so
that the hash changes exactly when the data does.

**Versions are immutable.** Registering new text under the same name created version 2 beside version 1;
it did not change version 1. The alias is the only mutable pointer: the listing set it to version 1, and
only a passing gate could have moved it. In a team, the store is a shared tracking server instead of a
local SQLite file, and the same code, with a different `set_tracking_uri`, gives everyone the same record.

### What a run must record

| Field | Example | Why |
|---|---|---|
| Model and exact revision | `Qwen/Qwen2.5-0.5B-Instruct` at a commit hash; or a provider's model ID | Names can move |
| Prompt version | `prompts:/trec-classifier/2` | The prompt is half the system |
| Evaluation set and its hash | `SetFit/TREC-QC test`, `sha256:…` | Scores on different sets are not comparable |
| Scoring method and judge | "first-token label log-probabilities"; judge model and prompt version | A new scorer is a new ruler |
| Code version | Git commit; container digest | Pre- and post-processing are code |
| Library versions | The lockfile, or the versions that matter | Defaults change between releases |
| Metrics, overall and per slice | `accuracy`, `accuracy_DESC`, … | The gate reads slices (§12.9) |
| Per-item results | `per_question.json` | Paired comparisons need them; a mean cannot be paired |
| Cost and latency | Tokens, dollars, seconds | Guardrails (§12.4) |

The per-item results are the field most often missing. A tracked mean cannot be compared with a later
candidate by a paired test, which is the comparison that has the power to decide (§12.3); per-item
results can.

### A registry for fine-tuned models

Chapter 8 produced adapters with a `manifest.json` (base model and revision, data hash, training
configuration) and a model card. A model registry stores them as one versioned unit with lineage: which
dataset version trained it, which evaluation runs scored it, which version serves now. The same alias
pattern applies: the gate of §12.9, run on the served (merged or quantized) artifact, is the only path by
which a model version becomes `production`. Keep the base model's license and the training data's
provenance with the entry, because a model's permitted uses are inherited from both.

> [!WARNING]
> **Common mistakes**
> - **Logging the mean but not the per-item results.** The next comparison cannot be paired.
> - **Recording "latest" or a branch name** instead of the revision it pointed to.
> - **An alias anyone can move.** Promotion should happen only through the gate.
> - **Prompts edited in a console with no history.** Every live prompt needs a version and an author.
> - **Untracked evaluation data.** A silently edited evaluation set makes old and new numbers
>   incomparable.

> [!IMPORTANT]
> **Interview focus:** "How do you version and track an LLM application?" Code, prompts and configuration
> in git or a prompt registry with numbered versions and aliases; models, data and images by immutable
> identifiers (revision hashes, content hashes, digests); one tracked run per evaluation with every
> version that produced it and per-item results for paired comparisons; and promotion only by the gate,
> which moves the alias and records the run that justified it.

> **Key takeaways**
> - Refer to artifacts by immutable identifiers: commits, revision hashes, content hashes, image digests,
>   numbered prompt versions.
> - A prompt registry gives versions and aliases; only the gate should move the `production` alias.
> - Log per-item results, not only means: paired comparisons need them.
> - A model registry keeps adapters, manifests, model cards and lineage together.

---

## 12.11 CI/CD for LLM Applications

> **In plain words.** CI runs checks on every change; CD carries a passing change toward production. An
> LLM application needs three tiers of checks: fast tests with a scripted model, an evaluation with a
> statistical gate, and checks after deployment. This section builds the workflow and shows the security
> settings that keep secrets and evaluations from being bypassed.

**Continuous integration** (CI) runs checks automatically on every proposed change; **continuous
delivery** (CD) carries a change that passed them toward production in repeatable steps. An LLM
application needs both, with one addition: some of its checks call a model, which costs money, takes
minutes, needs a secret, and returns a measurement with an error bar rather than a pass or a fail. This
section builds a small repository whose CI runs fast tests on every push, runs the evaluation set and
the release gate of §12.9 on every pull request, and blocks the merge when the gate says so.

### Three tiers of checks

| Tier | Runs on | Calls a model? | Cost and time | Blocks on |
|---|---|---|---|---|
| Unit tests with a scripted model | Every push | No | Seconds; free | Any failure |
| Evaluation set and release gate | Every pull request that can change behavior; nightly on `main` | Yes, with a secret | Minutes; dollars | The gate's reasons (§12.9) |
| Post-deployment checks: smoke evaluation in staging, canary | Every release | Yes | Minutes to days | Online metrics (§12.17) |

The tiers fail for different reasons. Unit tests catch broken code: a parser that crashes on an
unexpected reply, a prompt that lost a variable. The evaluation catches worse behavior from code that
works. Post-deployment checks catch what only production has: real configuration, real traffic, the
deployed artifact.

### The project

```text
ci_demo/
├── classify.py                  the product code: ask the model for a question's answer type
├── tests/test_classify.py       fast tests with a scripted model
├── evals/
│   ├── dataset.jsonl            the 500 TREC test questions with label and slice
│   ├── baseline.json            per-item results of the version on main
│   ├── run_eval.py              runs the dataset through the product code
│   ├── gate.py                  the release gate
│   └── eval_stats.py            the paired bootstrap of §12.9
├── pyproject.toml, uv.lock      dependencies, locked
└── .github/workflows/ci.yml     the workflow
```

The product code hides the model behind a one-method interface, so that tests can substitute a scripted
model:

```python
"""classify.py — the product code under test: ask a model for a question's answer type, and parse the
reply."""
from typing import Protocol

LABELS = ("abbreviation", "description", "entity", "human", "location", "number")
INSTRUCTION = ("Classify the question by the type of answer it expects. Reply with exactly one word: "
               "abbreviation, description, entity, human, location or number.")


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...


def parse(reply: str) -> str | None:
    """The label the reply starts with, or None."""
    words = reply.strip().lower().split()
    first = words[0].strip(".,:;!\"'") if words else ""
    return first if first in LABELS else None


def classify(question: str, llm: LLM) -> str:
    """The question's label, or "unknown" when the reply is not a label: never an exception."""
    if not question.strip():
        raise ValueError("empty question")
    return parse(llm.complete(INSTRUCTION, question.strip())) or "unknown"
```

### Tier 1: fast tests without a model

The tests check what is deterministic: that replies are parsed correctly, that a reply which is not a
label becomes `"unknown"` rather than an exception, that the prompt lists every label and carries the
trimmed question, and that an empty question is rejected before any model call. They do not test
whether the model classifies well; that is a measurement, and it belongs to the evaluation.

```python
"""test_classify.py — fast tests with a scripted model: no network, no secrets, milliseconds per test."""
import pytest

from classify import INSTRUCTION, LABELS, classify, parse


class FakeLLM:
    """Returns a fixed reply and records every call."""

    def __init__(self, reply: str):
        self.reply, self.calls = reply, []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply


@pytest.mark.parametrize("reply, expected", [("number", "number"), ("Location.", "location"),
                                             (" HUMAN\n", "human"), ("The answer is a number", None),
                                             ("", None)])
def test_parse(reply, expected):
    assert parse(reply) == expected


def test_a_reply_that_is_not_a_label_gives_unknown_not_an_error():
    assert classify("Who wrote Hamlet?", FakeLLM("I think it is a person")) == "unknown"


def test_the_prompt_lists_every_label_and_carries_the_trimmed_question():
    llm = FakeLLM("human")
    classify("  Who wrote Hamlet?  ", llm)
    system, user = llm.calls[0]
    assert system == INSTRUCTION and all(label in system for label in LABELS)
    assert user == "Who wrote Hamlet?"


def test_an_empty_question_is_rejected_before_any_model_call():
    llm = FakeLLM("number")
    with pytest.raises(ValueError):
        classify("   ", llm)
    assert llm.calls == []
```

### Tier 2: the evaluation and the gate

`run_eval.py` sends every question in the evaluation set through the same `classify` function that
production uses, with a real Claude client, and writes one result per item. Recording per-item results,
not a mean, is what makes the paired comparison of §12.9 possible.

```python
"""run_eval.py — run the evaluation set through the product code and write one result per item.
Usage: python evals/run_eval.py --out results/candidate.json   (reads ANTHROPIC_API_KEY)"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))          # the repository root
from classify import classify  # noqa: E402

DATASET = Path(__file__).with_name("dataset.jsonl")     # {"id", "question", "label", "slice"[, "must_pass"]}


class ClaudeLLM:
    def __init__(self, client, model: str):
        self.client, self.model = client, model

    def complete(self, system: str, user: str) -> str:
        reply = self.client.messages.create(model=self.model, max_tokens=10, system=system,
                                            messages=[{"role": "user", "content": user}])
        return "".join(block.text for block in reply.content if block.type == "text")


def evaluate(llm, rows: list[dict]) -> list[dict]:
    results = []
    for row in rows:
        predicted = classify(row["question"], llm)
        results.append({"id": row["id"], "slice": row["slice"], "predicted": predicted,
                        "correct": predicted == row["label"], "must_pass": row.get("must_pass", False)})
    return results


if __name__ == "__main__":
    from anthropic import Anthropic
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in DATASET.read_text().splitlines() if line.strip()]
    llm = ClaudeLLM(Anthropic(), os.environ.get("EVAL_MODEL", "claude-haiku-5-5"))   # pin the exact model id
    results = evaluate(llm, rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1))
    print(f"{sum(r['correct'] for r in results)}/{len(results)} correct -> {args.out}")
```

`gate.py` compares the candidate's results with the baseline's, item by item, and applies three of the
five checks listed in §12.9: non-inferiority of the overall score with a 2-point margin, a rule per
slice (a fall of 20 points or more with at least three items broken), and must-pass items. It lists
every reason for blocking, writes the report to the job summary that GitHub shows on the run's page,
and exits with status 1 to block.

```python
"""gate.py — the release gate CI runs after the evaluation; exit status 1 blocks the merge.
Usage: python gate.py BASELINE.json CANDIDATE.json
Each file is a list of {"id", "slice", "correct"[, "must_pass"]}."""
import json
import os
import sys
from pathlib import Path

import numpy as np

from eval_stats import paired_bootstrap_diff

MARGIN = 0.02          # the largest overall loss accepted (non-inferiority)
SLICE_DROP = 0.20      # a slice that loses this much accuracy blocks the release...
MIN_BROKEN = 3         # ...if at least this many of its items broke


def load(path: str) -> dict[str, dict]:
    return {row["id"]: row for row in json.loads(Path(path).read_text())}


def gate(baseline: dict[str, dict], candidate: dict[str, dict]) -> tuple[list[str], list[str]]:
    """Report lines and reasons to block; no reasons means the candidate may ship."""
    if baseline.keys() != candidate.keys():
        return [], ["the two runs do not cover the same items"]
    ids = sorted(baseline)
    a = np.array([baseline[i]["correct"] for i in ids])
    b = np.array([candidate[i]["correct"] for i in ids])
    diff, lo, hi, _ = paired_bootstrap_diff(a, b)
    lines = [f"overall {a.mean():.3f} -> {b.mean():.3f}: {diff:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})"]
    reasons = [] if lo > -MARGIN else [
        f"the overall loss may exceed {MARGIN:.0%} (CI lower bound {lo:+.3f})"]
    for name in sorted({baseline[i]["slice"] for i in ids}):
        m = np.array([baseline[i]["slice"] == name for i in ids])
        broken, drop = int((a[m] & ~b[m]).sum()), a[m].mean() - b[m].mean()
        lines.append(f"{name}: {a[m].mean():.3f} -> {b[m].mean():.3f} ({broken} of {m.sum()} broken)")
        if drop >= SLICE_DROP and broken >= MIN_BROKEN:
            reasons.append(f"slice {name} lost {drop:.0%} ({broken} items broke)")
    failed = [i for i in ids if baseline[i].get("must_pass") and not candidate[i]["correct"]]
    if failed:
        reasons.append(f"must-pass items failed: {', '.join(failed)}")
    return lines, reasons


if __name__ == "__main__":
    lines, reasons = gate(load(sys.argv[1]), load(sys.argv[2]))
    verdict = "BLOCK: " + "; ".join(reasons) if reasons else "PASS"
    report = "\n".join(["## Evaluation gate", *(f"- {line}" for line in lines), "", f"**{verdict}**"])
    print(report)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):          # shown on the workflow run's page
        with open(summary, "a", encoding="utf-8") as f:
            f.write(report + "\n")
    sys.exit(1 if reasons else 0)
```

Where does the baseline come from? It is the per-item result of the version now on `main`, committed
next to the dataset. When a change merges, the run on `main` produces the next baseline. Two cautions
follow from §12.9. First, the baseline must come from the same evaluation set, the same model ID and the
same scoring as the candidate; `gate.py` refuses runs whose items differ, but cannot tell that a model
ID changed. Second, if repeated runs of an unchanged system disagree on some items, evaluate the
baseline again in the same job, so both sides of the comparison share the same model version and the
same day's serving.

### The workflow

GitHub Actions reads workflows from `.github/workflows/`. Ours has three jobs: `test`, then `eval`, then
`required`, the single check that branch protection should require.

```yaml
name: ci

on:
  pull_request:
  push:
    branches: [main]

permissions:
  contents: read            # the token can read the code and nothing else

concurrency:                # a new push cancels the run it makes obsolete
  group: ci-${{ github.ref }}
  cancel-in-progress: true

jobs:
  test:                     # every push: fast, no secrets, no model
    runs-on: ubuntu-24.04
    timeout-minutes: 10
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
        with:
          persist-credentials: false
      - uses: astral-sh/setup-uv@36300bab3f61b84e19f32b6bd26b7897f3c7e951 # v10.4.2
      - run: uv sync --locked
      - run: uv run pytest -q tests

  eval:                     # after the tests pass: the evaluation set against the real model, then the gate
    needs: test
    # Pull requests from forks get no secrets; skip them rather than fail.
    if: github.event_name == 'push' || github.event.pull_request.head.repo.full_name == github.repository
    runs-on: ubuntu-24.04
    timeout-minutes: 60
    environment: evaluation  # holds the API key; can require a reviewer's approval
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
        with:
          persist-credentials: false
      - uses: astral-sh/setup-uv@36300bab3f61b84e19f32b6bd26b7897f3c7e951 # v10.4.2
      - run: uv sync --locked
      - name: Run the evaluation set
        env:
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
        run: uv run python evals/run_eval.py --out results/candidate.json
      - name: Gate against the baseline committed on main
        run: uv run python evals/gate.py evals/baseline.json results/candidate.json
      - uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9 # v7.0.2
        if: always()        # keep the results of a blocked run too: they explain the block
        with:
          name: eval-results
          path: results/
          retention-days: 30

  required:                 # the one check branch protection requires: a skipped job reports "Success"
    needs: [test, eval]
    if: always()            # run even when eval was skipped or failed, and fail unless it passed
    runs-on: ubuntu-24.04
    timeout-minutes: 5
    steps:
      - name: Fail unless the evaluation ran and passed
        env:
          RESULT: ${{ needs.eval.result }}
        run: |
          echo "evaluation: $RESULT"
          test "$RESULT" = success
```

Most of its lines are there for security or reliability:

- **`permissions: contents: read`** limits the token that the workflow receives to reading the code. A job
  that needs more asks for it explicitly.
- **Actions are pinned to full commit SHAs,** with the version as a comment. A tag such as `v7` can be
  moved, or deleted and recreated, by anyone who gains write access to the action's repository; a commit
  SHA cannot change. Dependabot can raise pull requests that update pinned SHAs. GitHub's security guide
  now recommends going further, with a workflow dependency lockfile (`.github/workflows/actions.lock`,
  generated by the `gh actions-lock` extension of the GitHub CLI), which records the exact commit of every
  action, including the actions that actions use, and which the guide says supersedes SHA pinning for
  repositories that adopt it.
- **`persist-credentials: false`** stops `actions/checkout` from leaving the token in the repository's git
  configuration, where any later step could read it.
- **`uv sync --locked`** installs exactly the versions in `uv.lock` and fails if the lockfile is out of
  date, so CI tests what the lockfile says.
- **The `test` job has no secrets and calls no model.** It runs on every push, including pushes to pull
  requests from forks.
- **Forks get no secrets.** For a pull request from a forked repository, GitHub passes no secrets other
  than a read-only `GITHUB_TOKEN` to the workflow. The `eval` job therefore skips forks rather than fail
  with a missing key. Do not "fix" this by switching to the `pull_request_target` trigger, which runs with
  the base repository's secrets: checking out and running a pull request's code under it hands those
  secrets to whoever wrote the pull request.
- **`environment: evaluation`** keeps the API key in an environment. Its secrets reach only jobs that name
  the environment, and only after the environment's protection rules pass, such as approval by a required
  reviewer; that lets a team control who can spend evaluation money. (On the GitHub Free plan,
  environments can be configured only for public repositories.)
- **The `required` job closes a hole.** GitHub reports a job skipped by its `if:` condition as "Success",
  and a skipped job does not block a merge even when it is a required check. Requiring `eval` directly
  would let every fork's pull request merge unevaluated. `required` runs always and fails unless `eval`
  ran and passed, so a fork's pull request cannot merge until a maintainer has reviewed the code, pushed
  it to a branch of the main repository and opened a pull request from there, which runs the evaluation.
- **`upload-artifact` with `if: always()`** keeps the per-item results of a blocked run too: they are what
  explains the block.
- **`concurrency` and `timeout-minutes`** cancel runs made obsolete by a new push, and stop a hung job
  from burning runner minutes and API spend for hours.

### Running the checks locally

The evaluation step calls Claude, which needs an API key; to show the gate on real data without one, the
demo replaces the step with stored results. `baseline.json` and `results/candidate.json` hold the
per-question results of the two Chapter 4 prompts that §12.9 compared: the prompt with the median
development score as the baseline, and the best-on-development prompt as the candidate. `run_eval.py`
itself was checked only with a scripted model. A small shell script, `ci_demo.sh`, runs the same
commands as the workflow, followed by two checkers for the workflow file: **actionlint**, a linter for
GitHub Actions workflows, and **check-jsonschema** with the published JSON Schema for workflow files.

Output from our run:

```text
$ pytest -q tests
........                                                                 [100%]
8 passed in 0.05s

$ python evals/gate.py evals/baseline.json results/candidate.json
## Evaluation gate
- overall 0.660 -> 0.626: -0.034 (95% CI -0.070 to +0.002)
- ABBR: 0.889 -> 0.000 (8 of 9 broken)
- DESC: 0.804 -> 0.674 (19 of 138 broken)
- ENTY: 0.479 -> 0.457 (6 of 94 broken)
- HUM: 0.892 -> 0.923 (0 of 65 broken)
- LOC: 0.704 -> 0.877 (0 of 81 broken)
- NUM: 0.451 -> 0.407 (17 of 113 broken)

**BLOCK: the overall loss may exceed 2% (CI lower bound -0.070); slice ABBR lost 89% (8 items broke)**
exit status 1

$ actionlint .github/workflows/ci.yml
no problems found
exit status 0

$ check-jsonschema --builtin-schema vendor.github-workflows .github/workflows/ci.yml
ok -- validation done
exit status 0
```

The eight tests take a fraction of a second. The gate blocks for two reasons: the overall interval
reaches a 7-point loss, beyond the 2-point margin; and the abbreviation slice, nine questions, lost all
eight answers it had right, which the slice rule catches although the Holm-corrected test of §12.9
missed it (p = 0.053). The exit status 1 is what fails the job, and with it the `required` check.

### What workflow checkers catch

A workflow that is valid YAML can still be wrong. The next listing plants five common mistakes in the
workflow, one at a time, and records what each checker says.

```bash
#!/usr/bin/env bash
# lint_mistakes.sh — plant one mistake at a time in the CI workflow and see which checker notices it.
cd "$(dirname "$0")"
TOOLS=../venv-tools/Scripts
WORKFLOW=ci_demo/.github/workflows/ci.yml
TMP=$(mktemp -d)

check() {                       # $1 describes the mistake, $2 is the sed edit that plants it
    sed "$2" "$WORKFLOW" > "$TMP/ci.yml"
    cmp -s "$WORKFLOW" "$TMP/ci.yml" && { echo "edit did not apply: $1"; return; }
    echo "$1"
    lint=$("$TOOLS/actionlint.exe" -no-color -format '{{range $e := .}}[{{$e.Kind}}] {{$e.Message}}
{{end}}' "$TMP/ci.yml" | head -1 | sed 's/\. available .*//; s/\. expected one of .*//')
    echo "  actionlint:   ${lint:-no problems found}"
    if "$TOOLS/check-jsonschema.exe" --builtin-schema vendor.github-workflows "$TMP/ci.yml" > /dev/null
    then echo "  JSON schema:  valid"
    else echo "  JSON schema:  invalid"
    fi
}

check "1. needs: names a job that does not exist"  's/needs: test/needs: tests/'
check "2. secret. instead of secrets."              's/secrets\.ANTHROPIC/secret.ANTHROPIC/'
check "3. a misspelled key (timeout-minute)"        's/timeout-minutes: 60/timeout-minute: 60/'
check "4. a runner label that does not exist"       's/runs-on: ubuntu-24.04/runs-on: ubuntu-2404/'
check "5. a misspelled event field in if:"          's/head\.repo\.full_name/head.repo.ful_name/'
rm -rf "$TMP"
```

Output from our run:

```text
1. needs: names a job that does not exist
  actionlint:   [job-needs] job "eval" needs job "tests" which does not exist in this workflow
  JSON schema:  valid
2. secret. instead of secrets.
  actionlint:   [expression] undefined variable "secret"
  JSON schema:  valid
3. a misspelled key (timeout-minute)
  actionlint:   [syntax-check] unexpected key "timeout-minute" for "job" section
  JSON schema:  invalid
4. a runner label that does not exist
  actionlint:   [runner-label] label "ubuntu-2404" is unknown
  JSON schema:  valid
5. a misspelled event field in if:
  actionlint:   no problems found
  JSON schema:  valid
```

actionlint caught four of the five mistakes, each with the rule that found it. The schema caught only
the misspelled key: a job that needs a job that does not exist, a misspelled context and an unknown
runner label are all well-formed according to the schema. Neither caught mistake 5, and it is the most
dangerous one. `github.event.pull_request.head.repo.ful_name` does not exist and evaluates to null, so
the `if:` condition is false on every pull request and the evaluation never runs on one. If `eval`
itself were the required check, every pull request would pass it, skipped and reported as a success.
With the `required` job, every pull request is blocked instead, and someone notices the same day. Run
actionlint in CI or as a pre-commit
hook, and design workflows so that a check that did not run counts as a failure.

### From merge to production

| Stage | What happens | Why |
|---|---|---|
| Build | Build the container image once (§12.12); push it; record its **digest** (`sha256:…`) | Every later stage runs exactly these bytes |
| Staging | Deploy the digest to a staging environment with production-like configuration | Configuration, secrets and network are part of the system |
| Smoke evaluation | Send a few dozen golden items through the deployed service, not the library | Catches a wrong model ID, a missing key, a template rendered differently |
| Canary | Route a small share of production traffic to the new version; compare online metrics (§12.2, §12.17) | Catches what only real traffic shows |
| Promote or roll back | Shift all traffic, or redeploy the previous digest; for a registry-served prompt, move the alias back (§12.10) | Rollback should be one command, rehearsed |

Deployment jobs need cloud credentials. Rather than storing long-lived access keys as secrets, let the
workflow sign in through **OpenID Connect (OIDC)**: the job requests a short-lived token from GitHub
(`permissions: id-token: write`), and the cloud trusts tokens issued for this repository and branch.
AWS calls this assuming an IAM role (the `aws-actions/configure-aws-credentials` action with
`role-to-assume`); Azure calls it a federated credential on an app registration or managed identity
(the `azure/login` action with a client, tenant and subscription ID, and no secret).

Two more patterns keep evaluation affordable. Run a small, fast subset on every push to a pull request
and the full set once, before merge. Run the large nightly evaluation on `main` with a `schedule:`
trigger through the Message Batches API, which costs half as much per token and returns results within
24 hours; it catches changes that come from outside the repository, such as an updated retrieval corpus
or a tool's API that changed. Be careful with path filters (`on: pull_request: paths:`): a required
workflow skipped by a path filter leaves its check "Pending" and blocks the merge, and GitHub's advice
is not to require workflows that can be skipped.

> [!WARNING]
> **Common mistakes**
> - **The model evaluation in the unit-test job.** It makes every push slow and expensive, and it fails
>   at random when the provider is slow.
> - **Secrets for pull requests through `pull_request_target`.** The pull request's code runs with them.
> - **Actions pinned to tags,** or not pinned at all.
> - **Requiring a job that can be skipped.** A skipped job reports success.
> - **A baseline from a different model ID, dataset or scorer** than the candidate.
> - **Deploying by tag rather than digest.** A tag can be rebuilt; a digest cannot.
> - **Long-lived cloud keys in repository secrets** where OIDC would do.

> [!IMPORTANT]
> **Interview focus:** "Design CI/CD for an LLM application." Fast deterministic tests with a scripted
> model on every push; the evaluation set and a statistical gate on every pull request, with the secret
> in a protected environment and no secrets for forks; a required final check that fails when the
> evaluation did not run; actions pinned to SHAs; one image built per commit and deployed by digest
> through staging, a smoke evaluation and a canary; OIDC instead of stored cloud keys; nightly full
> evaluations through a batch API.

> **Key takeaways**
> - Fast tests with a scripted model on every push; the evaluation and gate on pull requests, with the key
>   in a protected environment.
> - Forks get no secrets; never use `pull_request_target` to give them one.
> - A skipped job counts as success, so require a final job that fails unless the evaluation ran and
>   passed.
> - Pin actions to commit SHAs (or adopt GitHub's workflow lockfile); lint workflows with actionlint.
> - Build once, deploy by digest, use OIDC instead of stored cloud keys.

---

## 12.12 Containerizing an LLM Service with Docker

> **In plain words.** A container image packages the interpreter, dependencies and code, so that the bytes
> that passed the gate are the bytes that serve. This section writes a production Dockerfile for the
> Chapter 11 service, explains every line, and checks its lock file and base images without a Docker
> engine.

A **container image** is a file system snapshot (an operating system's user space, an interpreter,
libraries, your code) plus the command that starts it. The same image runs on a laptop, in CI, in
staging and in production, so "it worked on my machine" stops being an excuse: the bytes that passed the
gate are the bytes that serve. This section packages the assistant service of Chapter 11, the FastAPI
application with authentication, rate limits, caching, resilient model calls and streaming, and then
discusses images for services that run a model themselves.

### What goes into the image

| Belongs in the image | Stays out of the image |
|---|---|
| The interpreter, from a pinned base image | **Secrets**: API keys, database passwords. They are injected at run time from a secret store (§12.13–12.15) |
| Dependencies, installed from the lock file | **Configuration that differs per environment**: endpoints, model IDs, limits, given as environment variables |
| The application code | **State**: caches, sessions, conversation history, which live in Redis or a database |
| The start command | **Model weights,** usually: see "Images for self-hosted models" below |

A secret copied into any layer of an image stays in that layer even if a later instruction deletes it,
and anyone who can pull the image can read it.

### The Dockerfile

```dockerfile
# syntax=docker/dockerfile:1
# The assistant service of Chapter 11. Base images are pinned by digest: a tag can be moved, a digest cannot.
ARG PYTHON=python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
ARG UV=ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af

FROM ${UV} AS uv

# Build stage: install the locked dependencies into /app/.venv. Only the lock file decides versions.
FROM ${PYTHON} AS build
COPY --from=uv /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev

# Runtime stage: the interpreter, the environment and the code. No uv, no build tools, no root user.
FROM ${PYTHON}
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY svc/ ./svc/
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER 10001
EXPOSE 8000
# On SIGTERM, finish streams in flight for up to 60 s (the pod's grace period must be longer).
CMD ["uvicorn", "svc.app:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "60"]
```

Each choice has a reason:

- **Base images pinned by digest.** `python:3.13-slim` is a tag that is moved to a new build whenever the
  image is updated. Pinning `@sha256:…` makes the build reproducible; updates then arrive as deliberate
  changes that pass CI, which tools such as Dependabot and Renovate can propose automatically.
- **Two stages.** The build stage has uv and the package cache; the runtime stage receives only the
  finished virtual environment and the code. Build tools are not in the image that serves traffic, which
  makes it smaller and gives an attacker less to work with.
- **Layer order.** The lock file is copied and installed before the code. Docker reuses a layer when
  everything before it is unchanged, so a code change reuses the dependency layer instead of reinstalling
  every package. The `--mount=type=cache` keeps uv's download cache between builds without putting it in
  the image.
- **Locked, without development dependencies.** `uv sync --locked --no-dev` installs exactly what
  `uv.lock` records, fails if the lock is stale, and leaves pytest out. `UV_COMPILE_BYTECODE=1` compiles
  the code to bytecode during the build, so the container does not do it at start-up; `UV_LINK_MODE=copy`
  tells uv to copy files out of its cache rather than try hard links, which cannot cross from the cache
  mount to the image's file system; `UV_PYTHON_DOWNLOADS=never` makes uv use the image's interpreter.
- **A non-root user with a numeric ID.** A process that escapes the application should not be root.
  Kubernetes can enforce `runAsNonRoot` only when the image's user is numeric; with a user name, it cannot
  check, and refuses to start the container.
- **Exec-form `CMD`.** The JSON-array form starts uvicorn as the container's main process, so it receives
  the stop signal (SIGTERM) itself. The shell form (`CMD uvicorn …`) wraps it in `/bin/sh -c`, which does
  not pass the signal on, and the container is killed after the grace period instead of shutting down
  cleanly.
- **Graceful shutdown.** On SIGTERM, uvicorn stops accepting connections and waits up to 60 seconds for
  open responses, such as streams in progress, to finish. The orchestrator must wait longer than that
  before killing the container (§12.13).
- **One process per container.** The command starts a single uvicorn worker. Under an orchestrator, scale
  by adding containers rather than worker processes, so that each container's CPU and memory limits,
  health checks and restarts apply to one process.
- **`.dockerignore`** keeps `.env` files, the local virtual environment and `.git` out of the build
  context, so that no `COPY` can carry them into a layer by accident.

### Building, running and checking

With a Docker engine, the image is built, run and published like this:

```bash
docker build -t registry.example.com/assistant:1.4.0 deploy/
docker run --rm -p 8000:8000 --env-file .env.local registry.example.com/assistant:1.4.0
docker push registry.example.com/assistant:1.4.0      # prints the digest to deploy
docker buildx imagetools inspect python:3.13-slim    # what a tag points to now
```

We did not build this image for the book: the machine that produced this chapter's outputs had no
Docker engine running. Two checks need no engine, and CI can run them on every change: that the lock
file still matches `pyproject.toml`, and that each base image pinned by digest is still the image its tag
points to. The registry answers the second question over its HTTP API, with an anonymous pull token.

```bash
#!/usr/bin/env bash
# docker_check.sh — checks that need no Docker engine: is the lock file current, and are the base images
# that the Dockerfile pins by digest still the ones their tags point to? A moved tag means an update waits.
cd "$(dirname "$0")/deploy"
echo '$ uv lock --check'
../../venv-tools/Scripts/uv.exe lock --check 2>&1 | grep -v '^Using CPython'
echo "exit status ${PIPESTATUS[0]}"
echo
INDEX='application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json'
grep '^ARG .*@sha256:' Dockerfile | while IFS='=' read -r _ ref; do
  image=${ref%@*}; pinned=${ref#*@}; name=${image%:*}; tag=${image##*:}
  case $name in                         # an anonymous pull token from each registry
    ghcr.io/*)
      registry=ghcr.io; repo=${name#ghcr.io/}
      auth="https://ghcr.io/token?scope=repository:$repo:pull" ;;
    *)                                  # an official Docker Hub image
      registry=registry-1.docker.io; repo=library/$name
      auth="https://auth.docker.io/token?service=registry.docker.io&scope=repository:$repo:pull" ;;
  esac
  token=$(curl -s "$auth" | sed 's/.*"token":"\([^"]*\)".*/\1/')
  now=$(curl -sI -H "Authorization: Bearer $token" -H "Accept: $INDEX" \
             "https://$registry/v2/$repo/manifests/$tag" |
        tr -d '\r' | awk 'tolower($1) == "docker-content-digest:" {print $2}')
  echo "$image"
  echo "  pinned:      ${pinned:0:23}…"
  echo "  tag now:     ${now:0:23}…"
  if [ "$now" = "$pinned" ]; then
    echo "  up to date"
  else
    echo "  the tag has moved: rebuild on the new digest, run the tests and the gate, then update the pin"
  fi
done
```

Output from our run:

```text
$ uv lock --check
Resolved 36 packages in 1ms
exit status 0

python:3.13-slim
  pinned:      sha256:168d3a5d10f2152f…
  tag now:     sha256:168d3a5d10f2152f…
  up to date
ghcr.io/astral-sh/uv:0.13.13
  pinned:      sha256:b22461f453ec935b…
  tag now:     sha256:b22461f453ec935b…
  up to date
```

Both pins were current on the day of the run. When a tag moves, which for `python:3.13-slim` happens
whenever the image is rebuilt for a new Python patch release or updated Debian packages, the script says
so; the update is then a
pull request that changes the digest and passes the same tests and gate as any other change. Add a
vulnerability scanner, such as Trivy or Docker Scout, to the CI job that builds the image, and record
the image's digest, not its tag, as the version that was evaluated and deployed (§12.10, §12.11).

### Images for self-hosted models

A service that runs a model itself, such as an embedding model, a reranker, a fine-tuned classifier from
Chapter 8 or an LLM server, raises three more questions.

**GPU or CPU libraries.** On Linux, the default PyTorch package from PyPI includes CUDA. For
`torch` 2.15.0 on x86-64 with Python 3.13, the wheels for PyTorch and its CUDA and Triton dependencies
add up to about 3.0 GB to download, against 210 MB for the CPU-only build (sizes reported by PyPI and
the PyTorch package index on 9 December 2026; installed sizes are larger). A service that runs on CPU
should install the CPU build. With uv, point `torch` at PyTorch's CPU index:

```toml
[tool.uv.sources]
torch = { index = "pytorch-cpu" }

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true            # used only for packages that name it, never for anything else
```

For GPU serving of an LLM, start from the inference server's published image, such as
`vllm/vllm-openai` pinned to a version or digest, rather than building CUDA images yourself; §12.13
deploys it.

**Where the weights live.**

| Option | Advantages | Disadvantages |
|---|---|---|
| Inside the image | One immutable artifact; nothing to download at start-up | Images of many gigabytes; every node pulls the full image; a new model means a new image |
| Downloaded at start-up from a model hub or object storage | Small image; model version set by configuration | Start-up depends on the hub and the network; pin the revision, or a different model may load |
| A pre-loaded volume or node cache shared by replicas | Fast starts; one download per node or cluster | More infrastructure to manage |

Whichever you choose, pin the model revision (a commit hash on the Hugging Face Hub, a versioned object
path) and record it with the deployment, exactly as §12.10 records it for an evaluation.

**Cold starts.** A new replica of an LLM server must pull its image, load the weights into GPU memory and
often compile or warm up its kernels before it serves the first request, which can take minutes. That
delay decides how fast autoscaling can react to traffic (§12.13), and it is one reason teams keep a
minimum number of replicas running.

> [!WARNING]
> **Common mistakes**
> - **Secrets in the image,** including in a layer that a later instruction deletes from.
> - **`latest` or a moving tag as the base image.** Builds stop being reproducible.
> - **Running as root,** or as a named user that `runAsNonRoot` cannot verify.
> - **Shell-form `CMD`.** The application never sees SIGTERM, and streams in progress are cut off.
> - **Copying the code before installing dependencies.** Every code change reinstalls everything.
> - **The CUDA build of PyTorch in a CPU-only service.** Gigabytes of libraries that never run.
> - **Downloading "the latest" weights at start-up.** Two replicas can serve two different models.

> [!IMPORTANT]
> **Interview focus:** "How would you containerize an LLM service?" A multi-stage build from a base image
> pinned by digest; dependencies from a lock file, installed before the code is copied for layer caching;
> no secrets, environment-specific configuration or state in the image; a non-root numeric user; exec-form
> start command and graceful shutdown for streams; one process per container; images deployed by digest
> and scanned in CI; for model servers, the vendor's serving image, CPU or GPU libraries as the hardware
> requires, pinned weights, and a plan for cold starts.

> **Key takeaways**
> - Pin base images by digest; install from the lock file before copying the code.
> - No secrets, environment-specific settings or state in the image.
> - Run as a non-root numeric user, with an exec-form start command so that SIGTERM reaches the
>   application.
> - A CPU-only service should install CPU-only PyTorch: about 210 MB of wheels instead of about 3 GB.
> - Model servers: use the vendor's serving image, pin the model revision, and plan for cold starts.

---

## 12.13 Deploying on Kubernetes

> **In plain words.** Kubernetes keeps declared numbers of containers running, routes traffic to the ready
> ones, rolls out new versions and scales. This section deploys the assistant service and a vLLM model
> server, explains the settings that matter for streaming and GPUs, and validates the manifests.

**Kubernetes** runs containers on a cluster of machines, called **nodes**. You describe the state you
want in **manifests** (YAML documents such as "three copies of this image, reachable under this name,
never fewer than two during maintenance"), and the cluster's controllers work continuously to make
reality match: they start containers, restart crashed ones, replace failed nodes' work, roll out new
versions and scale. Managed services run the control plane for you: Amazon EKS, Azure Kubernetes
Service (AKS) and Google Kubernetes Engine (GKE). This section deploys the assistant service of §12.12
and a self-hosted LLM server, and explains each setting that matters for LLM workloads.

### The objects you need

| Object | What it does | In this section |
|---|---|---|
| **Pod** | One or more containers scheduled together on a node; the unit that starts and stops | Created by the Deployments |
| **Deployment** | Keeps a number of identical pods running; replaces them gradually on a new version | `assistant`, `llm-server` |
| **Service** | A stable name and address that spreads traffic over the ready pods | `assistant` |
| **ConfigMap, Secret** | Configuration and secrets, given to pods as environment variables or files | Referenced by `assistant` |
| **HorizontalPodAutoscaler (HPA)** | Changes a Deployment's replica count from a metric | `assistant` |
| **PodDisruptionBudget (PDB)** | Limits how many pods voluntary operations, such as node upgrades, may take down at once | `assistant` |
| **PersistentVolumeClaim (PVC)** | Storage that outlives a pod | The LLM server's model cache |
| **Ingress or Gateway** | HTTP routing from outside the cluster, with TLS | Not shown; cluster-specific |

### The API service

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: assistant
  labels: {app: assistant}
spec:
  replicas: 3
  revisionHistoryLimit: 5
  selector:
    matchLabels: {app: assistant}
  strategy:
    type: RollingUpdate
    rollingUpdate: {maxSurge: 1, maxUnavailable: 0}   # add a new pod before removing an old one
  template:
    metadata:
      labels: {app: assistant}
    spec:
      terminationGracePeriodSeconds: 90               # > preStop 10 s + uvicorn's 60 s for open streams
      securityContext:
        runAsNonRoot: true
        runAsUser: 10001
        seccompProfile: {type: RuntimeDefault}
      topologySpreadConstraints:                      # spread replicas across zones
        - maxSkew: 1
          topologyKey: topology.kubernetes.io/zone
          whenUnsatisfiable: ScheduleAnyway
          labelSelector:
            matchLabels: {app: assistant}
      containers:
        - name: api
          image: registry.example.com/assistant:1.4.0    # in a release: the digest CI built and evaluated
          ports:
            - {name: http, containerPort: 8000}
          envFrom:
            - configMapRef: {name: assistant-config}     # ASSIST_PROVIDER, ASSIST_MODEL, ASSIST_REDIS_URL...
          env:
            - name: ASSIST_API_KEY
              valueFrom:
                secretKeyRef: {name: assistant-secrets, key: provider-api-key}
          resources:
            requests: {cpu: 500m, memory: 512Mi}
            limits: {memory: 1Gi}                     # no CPU limit: throttling adds latency to every stream
          startupProbe:                               # liveness waits until the process has started
            httpGet: {path: /healthz, port: http}
            periodSeconds: 2
            failureThreshold: 30
          livenessProbe:                              # restart a process that no longer answers
            httpGet: {path: /healthz, port: http}
            periodSeconds: 10
            failureThreshold: 3
          readinessProbe:                             # receive traffic only when this replica is ready
            httpGet: {path: /readyz, port: http}
            periodSeconds: 5
            failureThreshold: 2
          lifecycle:
            preStop:
              sleep: {seconds: 10}                    # let the load balancer stop sending before SIGTERM
          securityContext:
            allowPrivilegeEscalation: false
            readOnlyRootFilesystem: true
            capabilities: {drop: [ALL]}
          volumeMounts:
            - {name: tmp, mountPath: /tmp}            # the one writable directory
      volumes:
        - name: tmp
          emptyDir: {sizeLimit: 64Mi}
```

**Rollout and placement.** Three replicas spread across availability zones survive the loss of a zone.
The rolling update adds one new pod, waits until it is ready, then removes an old one
(`maxSurge: 1, maxUnavailable: 0`), so capacity never drops during a release.

**Security.** The pod runs as user 10001, the numeric user of the image, and `runAsNonRoot` makes the
kubelet refuse to start it as root. The container cannot gain privileges, has no Linux capabilities,
uses the runtime's default system-call filter (seccomp), and has a read-only root file system with a
small writable `/tmp`. An attacker who gets code execution through, say, a prompt-injected tool call
finds very little to work with.

**Configuration and secrets.** Non-secret settings (provider, model ID, Redis address) come from a
ConfigMap; the provider's API key comes from a Secret. Kubernetes Secrets are only base64-encoded in the
API unless the cluster encrypts them at rest, and anyone allowed to read them in the namespace can read
the key (§11.15). In a cloud, keep the secret in the cloud's secret store (AWS Secrets Manager, Azure Key
Vault)
and sync or mount it into the pod, or better, use workload identity so the pod needs no key at all
(§12.14, §12.15).

**Resources.** `requests` are what the scheduler reserves on a node; `limits` are enforced while the
container runs. Exceeding the memory limit gets the container killed (`OOMKilled`), so the limit should
sit well above normal use. There is deliberately no CPU limit: a container over its CPU limit is
throttled, and throttling adds pauses to every stream the replica serves. The CPU request still
guarantees each replica its share.

**Probes.** The **startup probe** gives the process up to 60 seconds (30 checks, 2 seconds apart) to
start, and holds the other probes back until it succeeds. The **liveness probe** restarts a container
that stops answering `/healthz`. The **readiness probe** takes a replica out of the Service while
`/readyz` fails, without restarting it. Keep shared dependencies out of liveness and readiness: if Redis
or the model provider is down, failing the probe on every replica at once removes the whole service. The
service of §11.2 therefore reports a degraded dependency in `/readyz`'s response body but keeps
answering with success.

**Graceful termination.** When a pod is deleted during a rollout or a scale-down:

1. The pod is marked as terminating, and Kubernetes starts removing it from the Service's endpoints. Load
   balancers and other nodes learn this asynchronously, over a few seconds.
2. The `preStop` hook runs first: a 10-second `sleep` (a built-in action, stable since Kubernetes v1.34,
   so the image needs no `sleep` binary), during which traffic stops arriving.
3. The container receives SIGTERM. Uvicorn stops accepting connections and lets open streams finish, for
   up to 60 seconds (§11.9, §12.12).
4. At `terminationGracePeriodSeconds`, 90 seconds after the start, anything still running is killed.

The grace period must exceed the `preStop` delay plus the application's own drain time; if it does not,
long answers are cut off in mid-stream on every deployment.

### Service, autoscaling and the disruption budget

```yaml
apiVersion: v1
kind: Service
metadata:
  name: assistant
spec:
  selector: {app: assistant}
  ports:
    - {name: http, port: 80, targetPort: http}
```

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: assistant
spec:
  scaleTargetRef: {apiVersion: apps/v1, kind: Deployment, name: assistant}
  minReplicas: 3
  maxReplicas: 30
  metrics:
    # CPU says little about a service that mostly waits for a model: scale on requests in flight per pod,
    # a metric the service exports and a metrics adapter (for example the Prometheus adapter) serves.
    - type: Pods
      pods:
        metric: {name: assistant_requests_in_flight}
        target: {type: AverageValue, averageValue: "100"}
  behavior:
    scaleUp:
      policies:
        - {type: Percent, value: 100, periodSeconds: 60}        # at most double each minute
    scaleDown:
      stabilizationWindowSeconds: 600                          # keep capacity for 10 minutes after a peak
      policies:
        - {type: Pods, value: 2, periodSeconds: 120}
```

```yaml
apiVersion: policy/v1
kind: PodDisruptionBudget
metadata:
  name: assistant
spec:
  minAvailable: 2               # node upgrades and drains never take the service below two replicas
  selector:
    matchLabels: {app: assistant}
```

The Service gives the pods one stable name, `assistant`, inside the cluster. If streams pass through
a load balancer or an ingress, its idle timeout must be longer than the longest gap between events in a
stream; the heartbeats of §11.4 keep the gaps short.

The autoscaler does not use CPU. A service that spends most of its time waiting for a model API uses
little CPU while its concurrency rises toward its limits, so CPU-based scaling reacts late or never.
The HPA here scales on **requests in flight per pod**, a metric the service exports and a metrics
adapter (for example the Prometheus adapter) serves to Kubernetes, aiming at 100 per pod. Scale-up is
allowed to double the replicas each minute; scale-down waits 10 minutes after a peak and then removes
at most two pods every two minutes, because removing pods drains streams and traffic often returns.

The PodDisruptionBudget protects against voluntary disruptions, such as a node drain during a cluster
upgrade: Kubernetes evicts pods only while at least two remain available. It does not protect against
crashes or node failures; replicas spread across zones do.

### Serving a model on GPUs

For a self-hosted model, the cluster runs an inference server such as vLLM (§11.11) on GPU nodes.

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: llm-server
  labels: {app: llm-server}
spec:
  replicas: 1
  strategy:
    type: Recreate                  # a second copy would need a second GPU during the rollout
  selector:
    matchLabels: {app: llm-server}
  template:
    metadata:
      labels: {app: llm-server}
    spec:
      tolerations:                  # GPU node pools are usually tainted so that other pods stay off them
        - {key: nvidia.com/gpu, operator: Exists, effect: NoSchedule}
      containers:
        - name: vllm
          image: vllm/vllm-openai:v0.35.0
          command: ["vllm", "serve"]            # exec form: vLLM itself receives SIGTERM
          args: ["Qwen/Qwen2.5-7B-Instruct", "--max-model-len", "8192", "--gpu-memory-utilization", "0.90"]
          ports:
            - {name: http, containerPort: 8000}
          env:
            - name: HF_TOKEN
              valueFrom:
                secretKeyRef: {name: hf-token, key: token, optional: true}   # only gated models need it
          resources:
            requests: {cpu: "2", memory: 6G}             # the vLLM guide's example for a 7B model
            limits: {memory: 20G, nvidia.com/gpu: "1"}   # the device plugin finds a node with a free GPU
          startupProbe:                          # downloading and loading weights can take minutes
            httpGet: {path: /health, port: http}
            periodSeconds: 10
            failureThreshold: 60
          livenessProbe:                         # /health: the server's processes are alive
            httpGet: {path: /health, port: http}
            periodSeconds: 10
          readinessProbe:                        # /health_generate: the engine can generate
            httpGet: {path: /health_generate, port: http}
            periodSeconds: 10
          volumeMounts:
            - {name: model-cache, mountPath: /root/.cache/huggingface}
            - {name: shm, mountPath: /dev/shm}
      volumes:
        - name: model-cache                      # weights survive restarts instead of downloading again
          persistentVolumeClaim: {claimName: model-cache}
        - name: shm
          emptyDir: {medium: Memory, sizeLimit: 2Gi}
```

**Requesting a GPU.** GPUs are **extended resources** that the NVIDIA device plugin advertises on each
GPU node as `nvidia.com/gpu`. A container asks for whole GPUs in `limits`, and the scheduler places it
only on a node with that many free. GPU node pools are usually **tainted**, so that only pods that
**tolerate** the taint, such as this one, are scheduled there and ordinary pods do not occupy expensive
nodes. To choose a GPU model, select on the node labels that NVIDIA's GPU Feature Discovery adds, such as
`nvidia.com/gpu.product` and `nvidia.com/gpu.memory`. Since Kubernetes v1.34, **Dynamic Resource
Allocation** (DRA) is generally available as a richer alternative: pods claim devices through
`ResourceClaim` objects that can select on device attributes, which helps with sharing and with
mixed-GPU clusters; the device plugin remains the common path.

**Sizing.** Qwen2.5-7B-Instruct has 7.6 billion parameters, so about 15 GB of BF16 weights, before
the KV cache that holds each request's context (§11.11). It needs a GPU with comfortably more memory
than that, such as a 24 GB L4; §12.16 discusses the choice. `--max-model-len 8192` caps the context of a
request, which bounds the KV cache per sequence; `--gpu-memory-utilization 0.90` lets vLLM take 90% of
the GPU's memory for weights and cache.

**Settings specific to model servers.**

- **`Recreate` instead of a rolling update.** A rolling update would start the new pod before stopping the
  old one, which needs a second GPU. With one GPU, `Recreate` accepts a short outage instead; with several
  replicas, a rolling update with `maxUnavailable: 1` avoids needing spare GPUs.
- **A long startup probe.** Downloading and loading the weights can take minutes; the probe allows ten (60
  checks, 10 seconds apart) before the container is considered failed.
- **Two health endpoints.** vLLM's `/health` says only that the server's processes are alive, so it serves
  liveness; `/health_generate` checks that the engine can generate, so readiness uses it, as the vLLM
  deployment guide recommends.
- **A model cache on a persistent volume.** The weights are downloaded once and survive restarts.
- **Shared memory.** A memory-backed volume at `/dev/shm`, which vLLM needs for tensor-parallel inference
  across several GPUs.
- **Exec-form command,** so that vLLM receives SIGTERM itself.

**Autoscaling a model server** is harder than scaling the API service. A new replica needs a free GPU,
possibly a new node, and minutes to load the model. Scale on the server's own queue metrics, such as
vLLM's `vllm:num_requests_waiting` or its KV-cache usage `vllm:kv_cache_usage_perc`, rather than on GPU
utilization, which stays high under any load. Scaling to zero when idle, with KEDA or Knative, saves money
for internal tools but makes the first request after a quiet period wait for the full cold start.

### Validating manifests before applying them

The usual first check is schema validation: each manifest against the OpenAPI schema of the Kubernetes
version you run. The listing uses check-jsonschema with the schemas that the kubeconform tool also uses,
generated for Kubernetes v1.37 in their strict form, in which an unknown field is an error. It then
plants three mistakes in the Deployment.

```bash
#!/usr/bin/env bash
# k8s_check.sh — validate each manifest against the Kubernetes v1.37 OpenAPI schemas (strict: unknown
# fields are errors), then plant three mistakes in deployment.yaml and see which ones the schema catches.
cd "$(dirname "$0")/deploy/k8s"
CHECK=../../../venv-tools/Scripts/check-jsonschema.exe
BASE=https://raw.githubusercontent.com/yannh/kubernetes-json-schema/master/v1.37.0-standalone-strict
DEPLOYMENT=$BASE/deployment-apps-v1.json
for pair in deployment.yaml:deployment-apps-v1 llm-server.yaml:deployment-apps-v1 service.yaml:service-v1 \
            hpa.yaml:horizontalpodautoscaler-autoscaling-v2 pdb.yaml:poddisruptionbudget-policy-v1; do
  file=${pair%%:*}; schema=${pair##*:}
  printf '%-16s %-42s ' "$file" "$schema"
  $CHECK --schemafile "$BASE/$schema.json" "$file" 2>&1 | tail -1
done
echo
TMP=$(mktemp -d)
plant() {                       # $1 describes the mistake, $2 is the sed edit that plants it
  sed "$2" deployment.yaml > "$TMP/deployment.yaml"
  cmp -s deployment.yaml "$TMP/deployment.yaml" && { echo "edit did not apply: $1"; return; }
  if $CHECK --schemafile "$DEPLOYMENT" "$TMP/deployment.yaml" > /dev/null 2>&1
  then printf '%-58s schema: valid\n' "$1"
  else printf '%-58s schema: invalid\n' "$1"
  fi
}
plant "1. maxSurge: true (a boolean where a number is expected)" 's/maxSurge: 1,/maxSurge: true,/'
plant "2. a misspelled field (readinessProbes)"                    's/readinessProbe:/readinessProbes:/'
plant "3. grace period 30 s, shorter than preStop 10 s + 60 s"      's/Seconds: 90/Seconds: 30/'
rm -rf "$TMP"
```

Output from our run:

```text
deployment.yaml  deployment-apps-v1                         ok -- validation done
llm-server.yaml  deployment-apps-v1                         ok -- validation done
service.yaml     service-v1                                 ok -- validation done
hpa.yaml         horizontalpodautoscaler-autoscaling-v2     ok -- validation done
pdb.yaml         poddisruptionbudget-policy-v1              ok -- validation done

1. maxSurge: true (a boolean where a number is expected)   schema: invalid
2. a misspelled field (readinessProbes)                    schema: invalid
3. grace period 30 s, shorter than preStop 10 s + 60 s     schema: valid
```

All five manifests are valid. The schema caught the wrong type and the misspelled field. Without the
strict schema, `readinessProbes` would be ignored and the pods would run with no readiness probe. It did
not catch mistake 3, a valid number that makes every deployment cut streams off after 30 seconds,
because the schema checks the form of each field, not how fields relate to each other or to the
application. Those mistakes need policy checks written for them (tools such as kube-linter, Kyverno or
OPA Gatekeeper), a server-side dry run against a real cluster (`kubectl apply --dry-run=server`), and in
the end the smoke test of §12.11 on staging.

> [!WARNING]
> **Common mistakes**
> - **A grace period shorter than the drain time.** Streams are cut on every deployment.
> - **Shared dependencies in liveness or readiness probes.** One Redis outage removes every replica.
> - **CPU-based autoscaling for an API-bound service.** It never scales when it should.
> - **A rolling update of a one-GPU model server** that waits forever for a second GPU.
> - **GPU utilization as the scaling signal.** Scale on queue length and cache usage.
> - **Images referenced by tag in production manifests.** Deploy the digest CI evaluated.
> - **Secrets in ConfigMaps,** or Secrets readable by every workload in the namespace.

> [!IMPORTANT]
> **Interview focus:** "How would you deploy an LLM application on Kubernetes?" A Deployment with several
> replicas across zones, rolling updates that never drop capacity, a non-root read-only container,
> startup, liveness and readiness probes that do not depend on shared services, and a grace period longer
> than `preStop` plus stream drain time; an HPA on requests in flight rather than CPU, and a PDB; secrets
> from the cloud's secret store or workload identity. For self-hosted models: GPUs requested as
> `nvidia.com/gpu` on tainted node pools, a long startup probe, a persistent model cache, readiness on
> real generation, autoscaling on queue metrics, and a plan for cold starts.

> **Key takeaways**
> - Rolling updates that never drop capacity, replicas across zones, a non-root read-only container.
> - Probes must not depend on shared services, or one outage removes every replica.
> - Grace period > `preStop` delay + drain time, or streams are cut on every rollout.
> - Autoscale API services on requests in flight, model servers on queue length or KV-cache usage.
> - GPUs are requested as `nvidia.com/gpu` on tainted node pools; size them for weights plus cache.
> - Schema validation catches typos and wrong types, not settings that contradict each other.

---

## 12.14 Deploying on AWS

> **In plain words.** On AWS, Claude is reached through Amazon Bedrock, either its Messages API endpoint
> or the older runtime interface, with IAM credentials instead of an API key. The call itself is the same
> as on the Claude API; the client class decides the endpoint, the authentication and the format of the
> model ID. The service itself usually runs on ECS with Fargate or on EKS.

A production LLM application on a cloud has two halves: **calling the model**, through the cloud's model
service or directly through the model provider, and **running your own service**, the container of
§12.12, on the cloud's compute. This section covers both on Amazon Web Services; §12.15 does the same for
Azure. Cloud services change quickly, so the facts below were checked against the providers'
documentation on 9 December 2026; check them again before you rely on them.

### Calling Claude through AWS

There are three ways to call Claude from an AWS account, with different endpoints, model IDs and
billing:

| Option | Endpoint and API | Model ID | Python client |
|---|---|---|---|
| **Claude in Amazon Bedrock** | `bedrock-mantle.{region}.api.aws`, the Anthropic Messages API | `anthropic.claude-sonnet-5-5` | `AnthropicBedrockMantle(aws_region=…)` |
| **Bedrock runtime** (InvokeModel, Converse) | `bedrock-runtime.{region}.amazonaws.com`, the earlier Bedrock interface, which Anthropic's documentation now calls legacy | An inference profile: `global.anthropic.claude-sonnet-5-5`, or with a `us.`, `eu.`, `jp.` or `au.` prefix | `AnthropicBedrock(aws_region=…)` |
| **Claude Platform on AWS** | Operated by Anthropic, reached and billed through AWS | `claude-sonnet-5-5` | `AnthropicAWS()` |

All three take the same Messages request from the `anthropic` package (installed with the `bedrock`
extra for Bedrock), and they authenticate with AWS credentials rather than an Anthropic API key. The
next listing makes one call through each of five endpoints (the Claude API, the two Bedrock endpoints,
and the Azure and Google endpoints of §12.15) and prints what each client actually sends. Nothing leaves
the
machine: the clients are given an HTTP transport that answers every request itself, so the listing
needs no cloud account, and the credentials are placeholders.

```python
"""One Messages call, five endpoints: build each Claude client and look at the request it sends.

Nothing leaves the machine. A MockTransport from httpx2 (the HTTP library the SDK uses) answers every
request with a canned reply, so no cloud account is needed; the credentials are placeholders.
"""
import json
import os

import httpx2
from anthropic import Anthropic, AnthropicBedrock, AnthropicBedrockMantle, AnthropicFoundry, AnthropicVertex

os.environ.update(AWS_ACCESS_KEY_ID="AKIDEXAMPLE", AWS_SECRET_ACCESS_KEY="placeholder",
                  AWS_EC2_METADATA_DISABLED="true")          # no instance-metadata lookups

REPLY = {"id": "msg_0", "type": "message", "role": "assistant", "model": "m", "stop_reason": "end_turn",
         "content": [{"type": "text", "text": "pong"}], "stop_sequence": None,
         "usage": {"input_tokens": 8, "output_tokens": 2}}
sent: list[httpx2.Request] = []


def answer(request: httpx2.Request) -> httpx2.Response:
    sent.append(request)
    return httpx2.Response(200, json=REPLY)


http = httpx2.Client(transport=httpx2.MockTransport(answer))
entra_calls = 0


def entra_token() -> str:            # stands in for azure.identity.get_bearer_token_provider(...)
    global entra_calls
    entra_calls += 1
    return "entra-token"


PLATFORMS = {   # name: (client, the model string that platform expects)
    "Claude API": (Anthropic(api_key="sk-placeholder", http_client=http), "claude-haiku-5-5"),
    "Bedrock, bedrock-mantle": (AnthropicBedrockMantle(aws_region="us-east-1", http_client=http),
                                "anthropic.claude-haiku-5-5"),
    "Bedrock, bedrock-runtime": (AnthropicBedrock(aws_region="us-west-2", http_client=http),
                                 "global.anthropic.claude-haiku-5-5"),
    "Microsoft Foundry": (AnthropicFoundry(resource="example-resource", azure_ad_token_provider=entra_token,
                                           http_client=http), "claude-haiku-5-5"),
    "Vertex AI": (AnthropicVertex(project_id="my-project", region="global", access_token="gcp-token",
                                  http_client=http), "claude-haiku-5-5"),
}


def auth_of(request: httpx2.Request) -> str:
    if "x-api-key" in request.headers:
        return "x-api-key header"
    scheme, _, rest = request.headers["authorization"].partition(" ")
    if scheme == "AWS4-HMAC-SHA256":           # SigV4 credential scope: key/date/region/service/aws4_request
        _, _, region, service, _ = rest.split("Credential=")[1].split(",")[0].split("/")
        return f"AWS SigV4 signature, service '{service}', region {region}"
    return f"Authorization: {scheme} <token>"


for name, (client, model) in PLATFORMS.items():
    message = client.messages.create(model=model, max_tokens=64,
                                     messages=[{"role": "user", "content": "ping"}])
    request = sent[-1]
    body = json.loads(request.content)
    if "anthropic_version" in body:
        version = f"{body['anthropic_version']} in the body"
    else:
        version = f"{request.headers['anthropic-version']} in a header"
    print(f"{name}  ->  reply {message.content[0].text!r}")
    print(f"  {request.method} https://{request.url.host}")
    print(f"       {request.url.raw_path.decode()}")
    print(f"  auth:  {auth_of(request)}")
    print(f"  model: {body.get('model', 'in the URL')};  API version {version}")

client = PLATFORMS["Microsoft Foundry"][0]
for _ in range(2):
    client.messages.create(model="claude-haiku-5-5", max_tokens=64,
                           messages=[{"role": "user", "content": "ping"}])
print(f"\nEntra token provider calls after 3 Foundry requests: {entra_calls}")
```

Output from our run:

```text
Claude API  ->  reply 'pong'
  POST https://api.anthropic.com
       /v1/messages
  auth:  Authorization: Bearer <token>
  model: claude-haiku-5-5;  API version 2026-10-21 in a header
Bedrock, bedrock-mantle  ->  reply 'pong'
  POST https://bedrock-mantle.us-east-1.api.aws
       /anthropic/v1/messages
  auth:  AWS SigV4 signature, service 'bedrock-mantle', region us-east-1
  model: anthropic.claude-haiku-5-5;  API version 2026-10-21 in a header
Bedrock, bedrock-runtime  ->  reply 'pong'
  POST https://bedrock-runtime.us-west-2.amazonaws.com
       /model/global.anthropic.claude-haiku-5-5/invoke
  auth:  AWS SigV4 signature, service 'bedrock', region us-west-2
  model: in the URL;  API version 2026-10-21 in the body
Microsoft Foundry  ->  reply 'pong'
  POST https://example-resource.services.ai.azure.com
       /anthropic/v1/messages
  auth:  Authorization: Bearer <token>
  model: claude-haiku-5-5;  API version 2026-10-21 in a header
Vertex AI  ->  reply 'pong'
  POST https://aiplatform.googleapis.com
       /v1/projects/my-project/locations/global/publishers/anthropic/models/claude-haiku-5-5:rawPredict
  auth:  Authorization: Bearer <token>
  model: in the URL;  API version 2026-10-21 in the body

Entra token provider calls after 3 Foundry requests: 3
```

The call, `client.messages.create(...)`, is identical on every platform; the client class decides
everything else:

- **Where the model ID goes, and its format.** The Claude API and the Messages endpoints take a model in
  the body: a bare ID, or one with an `anthropic.` prefix on Bedrock. Bedrock runtime and Vertex AI put
  the model in the URL, and Bedrock runtime expects an **inference profile** ID with a geography prefix; a
  bare base ID returns an HTTP 400 error in most regions.
- **Authentication.** Both Bedrock endpoints sign each request with **AWS Signature Version 4**: a
  signature computed from the request, the time and the caller's AWS credentials, scoped to a service
  (`bedrock-mantle` or `bedrock`) and a region. There is no long-lived key in the request. The SDK finds
  credentials the way every AWS SDK does: environment variables, a profile, or the role of the compute the
  code runs on.
- **Where the API version goes.** The Messages endpoints read it from the `anthropic-version` header;
  Bedrock runtime and Vertex AI read it from the body. The SDK handles this; it matters when you debug raw
  requests, and because the current SDK sends version 2026-10-21, which Claude models up to 4.6 reject on
  Bedrock.

**Which to choose.** For new work, Claude in Amazon Bedrock offers the Messages API most directly. Its
global endpoint carries no price premium, while the regional endpoints, which keep processing in one
region, cost 10% more; Bedrock runtime's regional inference profiles carry the same premium for Claude 4.5
and later models. Some models are only on Bedrock runtime: Fable 5.2, for example, is not available on
bedrock-mantle. And features differ: on bedrock-mantle, the Files API, server tools such as web search,
web fetch and code execution, Message Batches, the Models API, Agent Skills and the MCP connector are
not supported. Check the platform's feature list against what your application uses before you choose,
and remember that the nightly batch evaluation of §12.11 needs the Message Batches API.

**Converse.** Bedrock runtime also offers the **Converse API**, a single request format that works across
the model providers on Bedrock, used from `boto3` (`bedrock-runtime` client, `converse` method). It suits
an application that switches between providers' models; system instructions go only in its top-level
`system` field. Applications built on Anthropic features call Claude through the `anthropic` client, as
the listing does.

**Credentials in production.** Give the compute an IAM role, and grant the role only what it needs:
the action that invokes models on the endpoint you use (`bedrock-mantle:CreateInference` for Claude in
Amazon Bedrock), limited to the models you use. On ECS the role is a **task role**; on EKS, a role mapped
to the pod's service account (EKS Pod Identity or IAM Roles for Service Accounts); on EC2, an instance
profile. Bedrock also offers bearer API keys (`AWS_BEARER_TOKEN_BEDROCK`), which Anthropic's
documentation ranks below roles: they are a secret to store, rotate and possibly leak.

**Quotas.** Bedrock enforces quotas per account, model and region, such as 2 million input tokens per
minute by default on bedrock-mantle. Request increases before a launch, not during one, and handle
throttling errors with the retries and fallbacks of §11.12.

### Running your service on AWS

| Service | What it is | Fits |
|---|---|---|
| **Amazon ECS on AWS Fargate** | Containers without servers to manage; you define tasks and services, AWS runs them | Most API services; the default choice |
| **ECS Express Mode** | One call (`aws ecs create-express-gateway-service`) with an image and two IAM roles creates an ECS service on Fargate with a load balancer, autoscaling and networking, at no extra charge | Getting a container online quickly |
| **Amazon EKS** | Managed Kubernetes (§12.13) | Teams already on Kubernetes; many services; GPU node groups |
| **AWS Lambda** | Functions run per request, at most 15 minutes each | Light, bursty endpoints and glue code; not long streams at high concurrency |
| **Amazon SageMaker AI** | Managed model hosting: real-time endpoints with vLLM-based large-model containers and an OpenAI-compatible path | Self-hosted and fine-tuned models without running GPU servers yourself |
| **Amazon EC2** | Virtual machines, including GPU instances | Full control; custom serving stacks |

AWS App Runner, earlier the simplest way to run a container on AWS, closed to new customers on 30 April
2026; existing customers can keep using it, and AWS recommends ECS Express Mode instead.

A typical production layout for the assistant service of Chapter 11 on AWS:

- **Compute:** an ECS service on Fargate running the image by digest, with at least two tasks in different
  availability zones, behind an Application Load Balancer whose idle timeout exceeds the longest silence
  in a stream.
- **Model access:** Claude through Bedrock, with the task role as the only credential.
- **State:** Amazon ElastiCache for the Redis cache and rate limits (§11.6, §11.10), and a managed
  PostgreSQL database (Amazon RDS or Aurora) for conversations and pgvector (§11.7).
- **Secrets:** AWS Secrets Manager, injected into the task as environment variables at start.
- **Observability:** logs and metrics in Amazon CloudWatch, traces exported with OpenTelemetry (§11.18).
- **Deployment:** the CI workflow of §12.11 signs in to AWS through OIDC, pushes the image to Amazon ECR,
  and updates the ECS service.

For a self-hosted model, the same layout replaces Bedrock with a SageMaker AI endpoint or an EKS GPU
node group running vLLM (§12.13). The choice between them is the usual one: SageMaker manages the
servers and charges for it; EKS gives control and asks for operations work.

> [!WARNING]
> **Common mistakes**
> - **A bare model ID on Bedrock runtime.** It needs an inference profile ID with a geography prefix.
> - **Access keys in environment variables or code** where a role would do.
> - **Assuming every Claude feature exists on every platform.** Check the feature list first.
> - **Choosing regional endpoints without a data-residency requirement.** They cost 10% more.
> - **Default quotas on launch day.** Request increases weeks ahead.
> - **Building new projects on AWS App Runner,** which no longer accepts new customers.

> [!IMPORTANT]
> **Interview focus:** "How would you deploy an LLM application on AWS?" Claude through Amazon Bedrock,
> using the Messages API endpoint or Bedrock runtime with inference profiles, authenticated by an IAM role
> with least privilege, with quotas raised ahead of launch and the platform's feature list checked; the
> service as a container on ECS with Fargate (or EKS for Kubernetes shops) across availability zones,
> with ElastiCache, a managed PostgreSQL database, Secrets Manager and CloudWatch; deployments from CI
> through OIDC; SageMaker AI or EKS GPU nodes for self-hosted models.

> **Key takeaways**
> - Same `messages.create` call everywhere; different hosts, model ID formats and authentication.
> - Bedrock runtime needs inference profile IDs such as `global.anthropic.…`; regional endpoints cost 10%
>   more.
> - Features differ by platform: check the list before choosing.
> - Use IAM roles, not keys; request quota increases before launch.
> - ECS on Fargate is the default home for a container; App Runner no longer accepts new customers.

---

## 12.15 Deploying on Azure

> **In plain words.** On Azure, Claude is reached through Microsoft Foundry and GPT models through Azure
> OpenAI, both called by deployment name and best authenticated with Microsoft Entra ID tokens from a
> managed identity. The service usually runs on Azure Container Apps or AKS.

Azure organizes model access around **Microsoft Foundry**, which hosts models from several providers,
Claude among them, alongside Azure OpenAI; and it runs containers on Azure Container Apps, Azure
Kubernetes Service (AKS) and App Service. As in §12.14, the facts below were checked against the
providers' documentation on 9 December 2026.

### Calling Claude through Microsoft Foundry

Claude in Microsoft Foundry serves the Anthropic Messages API at
`https://{resource}.services.ai.azure.com/anthropic/v1/`, where `{resource}` is the name of your Foundry
resource. The `anthropic` package's `AnthropicFoundry` client calls it, as the Foundry entry of
`cloud_clients.py` in §12.14 showed: the same `messages.create` call, a host derived from the resource
name, and a bearer token in the `Authorization` header.

```python
from anthropic import AnthropicFoundry
from azure.identity import DefaultAzureCredential, get_bearer_token_provider

# Microsoft Entra ID: the managed identity in Azure, your Azure CLI sign-in on a laptop; no key to store.
token_provider = get_bearer_token_provider(DefaultAzureCredential(), "https://ai.azure.com/.default")
client = AnthropicFoundry(resource="my-foundry-resource", azure_ad_token_provider=token_provider)
reply = client.messages.create(model="claude-sonnet-5-5",          # the deployment's name
                               max_tokens=1024, messages=[{"role": "user", "content": "Hello"}])
```

What differs from the Claude API:

- **The `model` parameter is the name of a deployment** that you create in your Foundry resource. It
  defaults to the model ID, such as `claude-sonnet-5-5`, and cannot be renamed after creation.
- **Authentication** is an API key (in an `api-key` or `x-api-key` header, or `ANTHROPIC_FOUNDRY_API_KEY`)
  or, better, a **Microsoft Entra ID** token. With Entra, the caller's identity needs a role on the
  resource, such as Foundry User or Cognitive Services User, and there is no secret to store or rotate.
  `DefaultAzureCredential` tries, in order, the credential sources it knows: a service principal in
  environment variables, workload identity on Kubernetes, a managed identity, and then developer sign-ins
  such as the Azure CLI. That suits code that runs both on laptops and in Azure; in production, a specific
  credential such as `ManagedIdentityCredential` fails loudly where the chain would quietly try another
  identity.
- **Token refresh.** Entra tokens typically expire after an hour. In the listing of §12.14, the SDK called
  the token provider once per request: three calls for three requests. That is cheap, because the provider
  that `get_bearer_token_provider` returns caches the token and asks Entra for a new one only when the
  cached token is within five minutes of expiry (the refresh window of the `azure-core` policy it wraps).
  Do not cache the token string yourself: a cached string expires, a provider does not.
- **Hosting and billing.** A deployment is either hosted on Azure (Global Standard, or US Data Zone
  Standard to keep processing in the United States) or hosted on Anthropic (Global Standard). Usage is
  billed through the Azure Marketplace in Claude Consumption Units.
- **Features.** Foundry does not offer the Admin API, Managed Agents, the Models API, Message Batches or
  server-side fallbacks; deployments hosted on Azure also lack code execution, the newer web tools, Agent
  Skills and the Files API. Check before you choose, as on AWS.
- **Operations.** Responses carry no `anthropic-ratelimit-*` headers, so rate-limit handling relies on
  status codes and retry headers (§11.12). Log the `request-id` and `apim-request-id` response headers:
  support needs both to trace a request.

### Calling Azure OpenAI

Azure OpenAI's current **v1 API** accepts the standard `openai` client: point `base_url` at the resource,
pass the deployment's name as `model`, and give no `api-version` parameter, which earlier versions of the
API required on every request. The client also accepts a token provider in place of a key:

```python
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import OpenAI

token_provider = get_bearer_token_provider(DefaultAzureCredential(),
                                           "https://cognitiveservices.azure.com/.default")
client = OpenAI(base_url="https://my-resource.openai.azure.com/openai/v1/", api_key=token_provider)
reply = client.chat.completions.create(model="my-gpt-deployment",
                                       messages=[{"role": "user", "content": "Hello"}])
```

With a mock transport, as in §12.14, this client sends a POST to `/openai/v1/chat/completions` with the
Entra token as a bearer token and the deployment name in the body. The same deployment-name rule as on
Foundry applies: the model string in your configuration names a deployment, so record which model and
version each deployment serves (§12.10).

### Running your service on Azure

| Service | What it is | Fits |
|---|---|---|
| **Azure Container Apps** | Serverless containers on managed Kubernetes; scales on HTTP traffic, queue length and other KEDA scale rules, including to zero | Most API services; the usual default |
| **Container Apps serverless GPUs** | GPU workload profiles (`Consumption-GPU-NC24-A100`, `Consumption-GPU-NC8as-T4`), billed per second and able to scale to zero; one GPU per replica, after a quota request | Self-hosted models with bursty traffic |
| **Azure Kubernetes Service (AKS)** | Managed Kubernetes (§12.13), with GPU node pools and Microsoft Entra Workload ID for pod identities | Teams already on Kubernetes; many services |
| **Azure App Service** | Managed web hosting that runs containers | Simple web applications |
| **Azure Machine Learning managed online endpoints** | Managed model hosting with versioned deployments and traffic splitting | Self-hosted and fine-tuned models without running servers |

A typical production layout for the assistant service on Azure:

- **Compute:** Azure Container Apps running the image by digest, with a minimum of two replicas and
  scaling on concurrent requests.
- **Model access:** Claude through Microsoft Foundry, or Azure OpenAI, with the app's **managed identity**
  holding the role on the resource, so the application has no model key at all.
- **State:** Azure Managed Redis for the cache and rate limits, and Azure Database for PostgreSQL with
  pgvector (§11.7).
- **Secrets:** Azure Key Vault for the secrets that remain, read with the same managed identity.
- **Observability:** Azure Monitor and Application Insights, with OpenTelemetry traces (§11.18).
- **Deployment:** the CI workflow of §12.11 signs in with a federated credential (OIDC), pushes the image
  to Azure Container Registry and updates the container app.

### AWS and Azure side by side

| Need | AWS | Azure |
|---|---|---|
| Claude through the cloud | Claude in Amazon Bedrock; Bedrock runtime; Claude Platform on AWS | Claude in Microsoft Foundry |
| Identity without stored keys | IAM roles (task role, EKS Pod Identity) | Managed identities, Entra Workload ID |
| Serverless containers | ECS on Fargate, ECS Express Mode | Azure Container Apps |
| Kubernetes | EKS | AKS |
| Managed model hosting | SageMaker AI | Azure Machine Learning online endpoints |
| Secrets | Secrets Manager | Key Vault |
| Monitoring | CloudWatch | Azure Monitor, Application Insights |
| CI sign-in | OIDC with an IAM role | OIDC with a federated credential |

Google Cloud has the same shape: Claude on **Vertex AI** (the `AnthropicVertex` client in §12.14's
listing, with bare model IDs and the model in the URL), Cloud Run for serverless containers, GKE for
Kubernetes, and service accounts with Workload Identity Federation for identity.

The choice of cloud is rarely made for the LLM application alone. It follows where the organization's
data, identity and contracts already are, because moving data across clouds costs money and compliance
reviews. What transfers between clouds is the architecture: a container deployed by digest, an identity
instead of keys, secrets in a managed store, and the model behind a client that one setting can point
at another platform.

> [!WARNING]
> **Common mistakes**
> - **Using a model ID where a deployment name is expected,** or forgetting which model a deployment
>   serves.
> - **API keys where a managed identity would do.**
> - **Caching an Entra token string** instead of keeping the token provider.
> - **Expecting `anthropic-ratelimit-*` headers on Foundry,** or not logging `apim-request-id`.
> - **Assuming feature parity** between the Claude API and a cloud deployment.

> [!IMPORTANT]
> **Interview focus:** "How would you deploy an LLM application on Azure?" Claude through Microsoft
> Foundry or GPT models through Azure OpenAI's v1 API, called by deployment name with Entra ID tokens from
> a managed identity; the service on Azure Container Apps (or AKS), with Key Vault, Azure Managed Redis,
> Azure Database for PostgreSQL and Application Insights; CI deployments through a federated credential;
> serverless GPUs or Azure Machine Learning endpoints for self-hosted models; and the same discipline as
> on any cloud: digests, identities, secrets in a managed store, quotas requested ahead.

> **Key takeaways**
> - The `model` field is a deployment name; record which model each deployment serves.
> - Prefer Entra ID with a managed identity; keep the token provider, which caches and refreshes tokens.
> - Foundry returns no `anthropic-ratelimit-*` headers; log `request-id` and `apim-request-id`.
> - Container Apps for most services, with serverless GPUs for bursty self-hosted models; AKS for
>   Kubernetes shops.
> - What transfers between clouds is the architecture: digests, identities, managed secrets.

---

## 12.16 GPU versus CPU Inference

> **In plain words.** Generating text one token at a time reads the whole model from memory for every
> step, so speed is usually limited by memory bandwidth, not computing power. This section measures that
> on a CPU, turns datasheets into estimates for GPUs, and shows how batching and quantization change the
> picture.

Whether a model runs on a GPU or a CPU, and on which GPU, decides most of a self-hosted model's cost and
latency. The decision rests on one observation: **generating text one token at a time is usually limited
by how fast the hardware can read memory, not by how fast it can compute.** This section shows why,
measures it on a CPU, and turns datasheet numbers into estimates you can check before renting hardware.

### Prefill and decode

A request is served in two phases (§3.9, §11.11):

- **Prefill** processes the whole prompt at once. Every weight is multiplied against all the prompt's
  tokens in large matrix-matrix products, so each byte read from memory feeds many arithmetic operations.
  Prefill is **compute-bound**, and it sets the time to first token.
- **Decode** produces one token per sequence per step. Each step multiplies every weight by one vector per
  sequence, so the whole model is read from memory to produce a single token per sequence. At small batch
  sizes, decode is **memory-bound**, and it sets the time between tokens.

The tool for reasoning about this is the **roofline model**. A computation's **arithmetic intensity** is
the number of operations it performs per byte it reads. Hardware has a peak compute rate and a peak
memory bandwidth; their ratio, the **ridge point**, is the intensity at which the two limits meet. Below
it, the computation is memory-bound; above it, compute-bound.

Decoding one sequence performs about 2 operations per parameter (a multiply and an add) and reads each
parameter once, which is 2 bytes in BF16: an intensity of about 1 operation per byte. An H100 SXM GPU
reads 3.35 TB/s and computes about 990 TFLOPS in BF16 on dense matrices (the 1,979 TFLOPS on NVIDIA's
product page assumes structured sparsity, which doubles the rate), so its ridge point is about 295
operations per byte. At batch size 1, decode uses well under 1% of the GPU's compute. Batching is the
remedy: a step that advances B sequences reads the weights once and performs B times the work, so
throughput grows almost in proportion to B until compute, or reading each sequence's KV cache, becomes the
limit. That is why the continuous batching of §11.11 matters so much.

### Measuring the bound on a CPU

If decode is memory-bound, the time per token at batch size 1 should be close to the size of the weights
divided by the memory bandwidth. The listing measures this machine's memory bandwidth by summing a 1 GiB
array, which is too large for the caches, on all of PyTorch's threads: one core alone cannot read memory
as fast as the memory delivers it, and a single-threaded sum (our first attempt, with NumPy) measured only
4.0 GB/s, which made the decode look four times faster than physics allows. The listing predicts
Qwen2.5-0.5B's time per token from the size of its weights, and compares the prediction with measured
decoding. It then decodes several sequences per step to see what batching does on a CPU.

```python
"""decode_roofline.py — why decoding one sequence is limited by memory bandwidth: measure this machine's
bandwidth, predict Qwen2.5-0.5B's time per token from the bytes of its weights, compare with the measured
time, then see what batching several sequences into one step does to throughput."""
import statistics
import time

import torch
from transformers import AutoModelForCausalLM

torch.set_grad_enabled(False)


def read_bandwidth(gib: float = 1.0, repeats: int = 5) -> float:
    """Bytes per second for summing a large float32 tensor: one pass over memory the caches cannot hold,
    on all of PyTorch's threads, because one core alone cannot read as fast as the memory delivers."""
    a = torch.ones(int(gib * 2**30) // 4)
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        a.sum()
        best = min(best, time.perf_counter() - start)
    return a.numel() * a.element_size() / best


model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float32).eval()
weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())   # tied embeddings counted once


def decode_step_seconds(batch: int, context: int = 200, steps: int = 16) -> float:
    ids = torch.randint(1000, 20000, (batch, context))
    out = model(ids, use_cache=True)
    cache, nxt = out.cache, out.logits[:, -1:].argmax(-1)
    start = time.perf_counter()
    for _ in range(steps):
        out = model(nxt, cache=cache)
        cache, nxt = out.cache, out.logits[:, -1:].argmax(-1)
    return (time.perf_counter() - start) / steps


bandwidth = statistics.median(read_bandwidth() for _ in range(3))
decode_step_seconds(1)                                                   # warm-up
step = statistics.median(decode_step_seconds(1) for _ in range(5))
predicted = weight_bytes / bandwidth
threads = torch.get_num_threads()
print(f"memory read bandwidth (sum over 1 GiB, {threads} threads): {bandwidth / 1e9:.1f} GB/s")
print(f"Qwen2.5-0.5B weights in float32: {weight_bytes / 1e9:.2f} GB, read once per decode step")
print(f"predicted time per token at batch 1: {predicted * 1000:.0f} ms ({1 / predicted:.1f} tokens/s)")
print(f"measured time per token at batch 1:  {step * 1000:.0f} ms ({1 / step:.1f} tokens/s), "
      f"{predicted / step:.0%} of the bandwidth bound")

print("\nbatch  ms per step  tokens/s  vs batch 1")      # one step yields one token per sequence
for batch in (1, 4, 16, 64):
    t = statistics.median(decode_step_seconds(batch) for _ in range(3))
    print(f"{batch:>5}  {t * 1000:>11.0f}  {batch / t:>8.1f}  {batch / t * step:>8.1f}x")
```

Output from our run:

```text
memory read bandwidth (sum over 1 GiB, 6 threads): 31.8 GB/s
Qwen2.5-0.5B weights in float32: 1.98 GB, read once per decode step
predicted time per token at batch 1: 62 ms (16.1 tokens/s)
measured time per token at batch 1:  127 ms (7.9 tokens/s), 49% of the bandwidth bound

batch  ms per step  tokens/s  vs batch 1
    1          124       8.1       1.0x
    4          266      15.0       1.9x
   16          590      27.1       3.4x
   64         1183      54.1       6.9x
```

**The bound holds, and real decoding reaches about half of it.** Reading memory on all six threads, this
laptop delivered 31.8 GB/s. Qwen2.5-0.5B in float32 is 1.98 GB, so no decode step can take less than 62
ms, about 16 tokens per second. The measured step took 127 ms, 7.9 tokens per second: 49 percent of the
bound. Reaching half of the memory bound is typical for a simple implementation: each of the model's 24
layers runs as a sequence of separate operations, reading and computing do not overlap perfectly, and
attention also reads the key-value cache. The bound is an upper limit, useful because it is easy to
compute before anything runs.

**A measurement that beats a physical bound is a broken measurement.** The first run of this listing
summed the array with NumPy on one thread, measured 4.0 GB/s, and predicted 493 ms per token; the model
then decoded four times faster than that "bound". One core cannot request memory fast enough to use the
memory's full bandwidth, so the single-threaded sum measured the core, not the memory. The decode itself
runs on six threads, and the probe must read memory the same way the workload does.

**Batching raised throughput, by less than on a GPU.** Advancing 64 sequences per step produced 54.1
tokens per second, 6.9 times the single sequence, while each step took 9.5 times as long (1,183 ms against
124). Already at batch 4 the step took twice as long as at batch 1. A CPU has little compute for each byte
of bandwidth, so the extra work of a batch soon costs time of its own; on a GPU, whose ridge point is near
300 operations per byte, decode stays memory-bound up to batches of hundreds of sequences, and throughput
grows almost in proportion to the batch.

**Throughput and latency pull apart.** At batch 64, each sequence received one token every 1.18 seconds, a
tenth of its speed when decoded alone. A serving engine chooses the batch size against a latency target
per user: the continuous batching of §11.11 keeps the batch as large as a target for the time per output
token (§11.4) allows.

### From datasheets to estimates

The same arithmetic gives an upper bound for any GPU before you rent one. Take Qwen2.5-7B-Instruct,
the model of §12.13: 7.6 billion parameters, 15.2 GB in BF16. Its key-value cache, with 28 layers, 4
key-value heads of dimension 128 and 2 bytes per value, takes 2 × 28 × 4 × 128 × 2 = 57,344 bytes per
token, so a full 8,192-token sequence holds 0.47 GB. With 90% of the GPU's memory available to vLLM:

| GPU | Memory | Bandwidth | Decode bound at batch 1 (bandwidth ÷ 15.2 GB) | Left for the KV cache | Full 8,192-token sequences that fit |
|---|---|---|---|---|---|
| NVIDIA L4 | 24 GB | 300 GB/s | 20 tokens/s | 6.4 GB | 13 |
| NVIDIA H100 SXM | 80 GB | 3.35 TB/s | 220 tokens/s | 56.8 GB | 120 |
| NVIDIA H100 NVL | 94 GB | 3.9 TB/s | 256 tokens/s | 69.4 GB | 147 |
| NVIDIA H200 | 141 GB | 4.8 TB/s | 315 tokens/s | 111.7 GB | 237 |

Memory and bandwidth are from NVIDIA's product pages; the other columns are arithmetic. They are upper
bounds: real decoding reaches a fraction of the bandwidth bound, and activations and the runtime take
some of the memory counted here as free for the cache. Two lessons survive the approximations. First,
**bandwidth sets the speed of a single stream**: the H100 decodes one sequence about eleven times faster
than the L4, in line with the ratio of their bandwidths. Second, **memory left after the weights sets
concurrency**: most requests are far shorter than 8,192 tokens, but the L4's 6.4 GB of cache space fills
quickly under load, while the H100's 57 GB holds roughly nine times as many tokens. Quantizing the
weights to 8 or 4 bits (§8.14) helps on both counts: fewer bytes to read per token, and more memory left
for the cache.

### Choosing hardware

| Workload | Usually runs well on |
|---|---|
| Embedding models, rerankers, classifiers up to a few hundred million parameters | CPU, especially with batching and ONNX Runtime or a quantized model; GPU when volume is high |
| Small LLMs (0.5B to 3B) for low-traffic internal tools, offline jobs, edge devices | CPU with a quantized model (llama.cpp and similar engines), accepting a few tokens per second per stream |
| 7B to 14B models with interactive latency | One GPU with 24 GB or more (an L4 or similar); BF16 or quantized |
| 30B to 70B models | One or more 80 GB-class GPUs, or quantized models on fewer GPUs; tensor parallelism across GPUs |
| Larger models, long contexts, high concurrency | Multi-GPU servers (H100, H200 and newer), tensor and pipeline parallelism |

The cost per million generated tokens on a GPU is its hourly price divided by the tokens it produces in
an hour at the utilization you actually achieve. That utilization, not the GPU's peak, is what decides
whether self-hosting beats an API: a GPU that serves full batches around the clock can be much cheaper
per token than an API, and one that waits idle for requests most of the day is much more expensive.
Use your cloud's current prices and your own traffic profile, measured, not the datasheet's.

> [!WARNING]
> **Common mistakes**
> - **Choosing a GPU by its TFLOPS.** Interactive decoding is limited by memory bandwidth.
> - **Forgetting the KV cache** when checking whether a model fits. The weights fitting is not enough.
> - **Benchmarking at batch size 1 only,** or only at full batches. Measure the batch sizes your traffic
>   produces.
> - **Comparing self-hosted cost at 100% utilization** with API prices.
> - **Running a CPU-only service with GPU libraries,** or a GPU service whose batches never fill.

> [!IMPORTANT]
> **Interview focus:** "GPU or CPU for serving, and which GPU?" Prefill is compute-bound and decode is
> memory-bound at small batch sizes, so single-stream speed is bounded by bandwidth divided by the bytes
> of the weights, and batching raises throughput until compute or KV-cache reads limit it. Size the GPU by
> weights plus KV cache for the concurrency you need; quantize to cut both; use CPUs for small models and
> offline work; and compare costs at the utilization you will really achieve.

> **Key takeaways**
> - Prefill is compute-bound; decode at small batch sizes is memory-bound.
> - Single-stream decode speed ≈ bandwidth ÷ bytes of weights: about 20 tokens/s for a 15 GB model on an
>   L4, 220 on an H100 SXM.
> - Batching reads the weights once for many sequences and raises throughput until compute or KV-cache
>   reads dominate.
> - Memory left after the weights sets how many sequences fit; quantization helps both speed and capacity.
> - Compare costs at the utilization you will really achieve.
> - On a laptop CPU (31.8 GB/s), Qwen2.5-0.5B in float32 is bounded at 16 tokens/s and reached 7.9;
>   batching 64 sequences gave 6.9× the throughput at a tenth of the speed per sequence.

---

## 12.17 Online Evaluation and Monitoring

> **In plain words.** After launch, the questions change, providers update models and corpora grow. Online
> evaluation watches operational metrics, feedback, judged samples of traces and drift in the inputs, and
> runs A/B tests that do not fool you. This section measures drift detection on real question sets and
> simulates what peeking does to an A/B test.

Offline evaluation answers "is this version good on the questions we chose?" Online evaluation answers
"is the live system doing well on the questions users actually ask, today?" The two differ because users
ask questions nobody anticipated, traffic changes, providers update their models, and retrieval corpora
grow (§12.2). This section covers what to watch in production, how to evaluate quality without labels,
how to notice that traffic has changed, and how to run an A/B test that does not fool you.

### What to watch

| Family | Signals | Available |
|---|---|---|
| **Operational** | Error and timeout rates, time to first token, time per output token, rate-limit rejections, fallbacks taken, tokens and cost per request | Immediately, on every request (§11.18) |
| **Explicit feedback** | Thumbs up or down, ratings, reported problems | On a small, self-selected share of requests |
| **Implicit feedback** | Regenerations, rephrased follow-up questions, copying the answer, abandoned sessions, escalation to a human | On most requests, but noisy and indirect |
| **Judged quality** | An LLM judge or a detector on a sample of traces: faithfulness to sources (§12.8), policy compliance, task success | Minutes to hours later, for a sample |
| **Safety** | Refusal rate on benign requests, personal data in outputs, prompt-injection attempts, blocked tool calls | Immediately, from guardrails (§11.16) |
| **Input drift** | Whether this week's questions look like the ones the system was evaluated on | Daily, without any labels |

No single family is enough. Operational metrics say nothing about whether answers are right; explicit
feedback is sparse and comes mostly from unhappy users; judges are approximate; drift says that
something changed, not whether quality fell. Together, they triangulate.

### Evaluating sampled traces

The traces of §11.18, and the agent traces of §9.14, already record each request's inputs, retrieved
documents, tool calls and output.
Online evaluation runs judges and detectors over a sample of them, asynchronously, off the request path:

- **Sample deliberately.** A uniform random sample (say 1% to 5%) estimates overall rates; add every trace
  with negative feedback, an error or a fallback, and oversample small slices (a new customer, a rare
  language) so their estimates have usable error bars.
- **Use the calibrated judges of §12.5,** with versioned prompts. Report judged rates with confidence
  intervals, and keep a few hundred human-labeled traces per quarter to check that the judge still agrees
  with people on today's traffic.
- **Respect the data.** Production traces contain personal data. Redact before evaluation where possible,
  limit retention, and check that users' agreements allow the use; sending traces to a third-party judge
  is a data transfer like any other.
- **Close the loop.** A failure found online becomes a golden-set item (§12.3) and a regression test
  (§12.9), so that it is checked before every later release.

### Noticing that the traffic has changed

Labels arrive late or never, but a change in the questions themselves can be detected immediately, by
comparing each day's questions with the ones the system was evaluated on. The listing embeds questions
with a small sentence encoder and computes three statistics per daily window of 200 questions:

- **AUC of a classifier two-sample test:** train a classifier to tell the window from the reference set;
  an AUC near 0.5 means it cannot, and the two look alike.
- **Centroid shift:** the distance between the mean embedding of the window and that of the reference.
- **Novelty:** the share of questions whose most similar reference question is less similar than for 95%
  of drift-free questions.

The reference is 800 TREC questions. Alarm thresholds come from ten drift-free windows of other TREC
questions: an alarm sounds when a statistic exceeds its 95th percentile there. Then a growing share of
new questions is mixed in over six days: SQuAD questions, which share TREC's form (short factual
questions) but come from different topics, and GSM8K math word problems, a new form altogether.

```python
"""drift_monitor.py — notice that production questions have changed before any label arrives. Daily windows
of TREC questions into which a growing share of new questions is mixed: SQuAD questions (same form, new
topics) or GSM8K word problems (a new form)."""
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

trec = load_dataset("SetFit/TREC-QC")["train"].shuffle(seed=0)["text"]
NEW = {"SQuAD": load_dataset("rajpurkar/squad_v2", split="validation").shuffle(seed=0)["question"],
       "GSM8K": load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=0)["question"]}
encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
embed = lambda texts: encoder.encode(texts, normalize_embeddings=True)
WINDOW = 200
SHARE_NEW = [0.0, 0.02, 0.05, 0.10, 0.20, 0.40]          # share of new questions, day by day

reference = embed(trec[:800])                            # the traffic the system was evaluated on
pool_old = iter(trec[800:])


def drift_auc(window: np.ndarray) -> float:
    """Classifier two-sample test: can a model tell this window from the reference? 0.5 means it cannot."""
    X = np.vstack([reference, window])
    y = np.r_[np.zeros(len(reference)), np.ones(len(window))]
    p = cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=5, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def centroid_shift(window: np.ndarray) -> float:
    return float(np.linalg.norm(window.mean(0) - reference.mean(0)))


def nearest(window: np.ndarray) -> np.ndarray:
    """Each question's cosine similarity to its most similar reference question."""
    return (window @ reference.T).max(axis=1)


# Thresholds from windows with no drift: the 95th percentile of each statistic over 10 clean windows.
clean = [embed([next(pool_old) for _ in range(WINDOW)]) for _ in range(10)]
novel_below = np.percentile(np.concatenate([nearest(w) for w in clean]), 5)   # 5% of clean ones are "novel"
novelty = lambda w: float((nearest(w) < novel_below).mean())
STATS = {"AUC": drift_auc, "shift": centroid_shift, "novel": novelty}
limits = {k: np.percentile([f(w) for w in clean], 95) for k, f in STATS.items()}
print("alarm thresholds from 10 drift-free windows:", ", ".join(f"{k} > {v:.3f}" for k, v in limits.items()))
print(f"(a question is novel if no reference question has cosine similarity {novel_below:.3f} or more)")

for name, questions in NEW.items():
    pool_new = iter(questions)
    print(f"\nnew questions from {name}")
    print(f"{'day':>3}{'new share':>11}{'AUC':>8}{'shift':>8}{'novel':>8}  alarms")
    for day, share in enumerate(SHARE_NEW, start=1):
        n_new = int(round(share * WINDOW))
        texts = [next(pool_new) for _ in range(n_new)] + [next(pool_old) for _ in range(WINDOW - n_new)]
        window = embed(texts)
        stats = {k: f(window) for k, f in STATS.items()}
        alarms = [k for k, v in stats.items() if v > limits[k]]
        print(f"{day:>3}{share:>11.0%}" + "".join(f"{v:>8.3f}" for v in stats.values())
              + f"  {', '.join(alarms) or '-'}")
    held_out = questions[-1000:]
    print(f"of 1,000 other {name} questions, {novelty(embed(held_out)):.0%} count as novel; "
          f"{np.mean([len(q.split()) for q in held_out]):.1f} words on average "
          f"(TREC {np.mean([len(q.split()) for q in trec[:800]]):.1f})")
```

Output from our run:

```text
alarm thresholds from 10 drift-free windows: AUC > 0.516, shift > 0.077, novel > 0.070
(a question is novel if no reference question has cosine similarity 0.333 or more)

new questions from SQuAD
day  new share     AUC   shift   novel  alarms
  1         0%   0.496   0.080   0.040  shift
  2         2%   0.435   0.069   0.050  -
  3         5%   0.551   0.081   0.035  AUC, shift
  4        10%   0.467   0.070   0.045  -
  5        20%   0.486   0.078   0.090  shift, novel
  6        40%   0.581   0.106   0.050  AUC, shift
of 1,000 other SQuAD questions, 16% count as novel; 10.1 words on average (TREC 10.4)

new questions from GSM8K
day  new share     AUC   shift   novel  alarms
  1         0%   0.474   0.070   0.030  -
  2         2%   0.507   0.076   0.060  -
  3         5%   0.522   0.082   0.105  AUC, shift, novel
  4        10%   0.400   0.087   0.105  shift, novel
  5        20%   0.494   0.139   0.140  shift, novel
  6        40%   0.672   0.247   0.180  AUC, shift, novel
of 1,000 other GSM8K questions, 50% count as novel; 46.3 words on average (TREC 10.4)
```

**A change of form is caught early.** GSM8K word problems are more than four times as long as TREC
questions (46.3 words against 10.4) and are about arithmetic, and half of them count as novel. From day 3,
when they make up 5 percent of the traffic, the centroid shift and the novelty share were above their
thresholds every day, and both grew with the share: novelty from 0.105 to 0.180, the shift from 0.082 to
0.247. A monitor watching these two numbers would have raised the alarm on the third day.

**A change of topic is nearly invisible until it is large.** SQuAD questions have TREC's form (10.1 words
on average) and only 16 percent of them count as novel, against 5 percent of drift-free questions by
construction. Up to 20 percent of the traffic, the alarms came and went with no pattern: the shift crossed
its threshold on days 1, 3 and 5 but not on days 2 and 4, and novelty only on day 5. Only at 40 percent
did two statistics stand clearly above their thresholds (AUC 0.581, shift 0.106). A new topic asked in the
familiar form looks, to a sentence encoder, much like the old traffic, and it is exactly the kind of
change that can hurt quality, because the questions look answerable.

**Drift-free days raise alarms too.** Day 1 of the SQuAD stream had no new questions at all, and the shift
still crossed its threshold (0.080 against 0.077). That is the threshold doing what it was set to do: the
95th percentile of ten drift-free windows is exceeded on roughly one drift-free day in twenty, or more
often, since a percentile from ten values is itself uncertain, and three statistics give three chances a
day. In production, set thresholds on months of drift-free windows rather than ten, require an alarm on
two consecutive days or from two statistics before paging anyone, and treat an alarm as a reason to look
at the questions, not as a verdict.

**The classifier test was the least stable at small shares.** For GSM8K it crossed its threshold at 5
percent (0.522), then fell to 0.400 at 10 percent and 0.494 at 20, before reaching 0.672 at 40. A
classifier trained on 200 window questions against 800 reference questions, in 384 dimensions, has little
to learn from 10 or 20 different questions, and its cross-validated AUC scatters around 0.5, below it as
easily as above. It earns its place on large shifts, and because it scores every question, the window's
highest-scoring questions show what changed.

None of these statistics says whether quality changed. Word problems would defeat a question-type
classifier; new trivia topics might not. An alarm is the trigger to sample the new questions, judge or
label them as described earlier in this section, and add the ones that matter to the golden set (§12.3).

### A/B tests online

An A/B test randomly splits live traffic between the current version and a candidate and compares an
outcome, such as the rate of thumbs-up or of resolved conversations. Three rules come first. Randomize
by user, not by request, so that each user sees one version and outcomes stay independent. Fix the
primary metric, the guardrail metrics and the sample size before the start, using the power calculations
of §12.3. And do not stop the test the first time the result looks significant.

The last rule is the one most often broken, because dashboards show a p-value that updates every hour.
The listing simulates 4,000 A/B tests of a thumbs-up rate of 70%, in which each arm receives up to 10,000
users, and checks the result after every 200 users per arm. It compares three rules: one test at the
planned end; stopping at the first look with p < 0.05 ("peeking"); and stopping at the first look beyond
a single corrected boundary, chosen by simulation so that, with no real difference, the chance of
crossing it at any of the 50 looks is 5%.

```python
"""ab_peeking.py — an online A/B test of a thumbs-up rate, checked after every 200 users per arm: how often
does stopping at the first p < 0.05 declare a winner when there is none, and what does a corrected boundary
cost?"""
import numpy as np
from scipy.stats import norm

rng = np.random.default_rng(0)
BASE, LOOK_EVERY, LOOKS, TRIALS = 0.70, 200, 50, 4000          # up to 10,000 users per arm


def z_paths(lift: float, trials: int = TRIALS) -> np.ndarray:
    """The two-proportion z statistic at each look, for many simulated experiments (trials x looks)."""
    a = rng.binomial(LOOK_EVERY, BASE, size=(trials, LOOKS)).cumsum(axis=1)
    b = rng.binomial(LOOK_EVERY, BASE + lift, size=(trials, LOOKS)).cumsum(axis=1)
    n = LOOK_EVERY * np.arange(1, LOOKS + 1)
    pooled = (a + b) / (2 * n)
    return (b - a) / n / np.sqrt(2 * pooled * (1 - pooled) / n)


fixed_z = norm.isf(0.025)                                       # 1.96: one test, at the planned end
calibration = np.abs(z_paths(0.0)).max(axis=1)
boundary = np.quantile(calibration, 0.95)          # one boundary for every look, 5% error overall
print(f"looks: every {LOOK_EVERY} users per arm, {LOOKS} looks; corrected boundary |z| > {boundary:.2f} "
      f"(instead of {fixed_z:.2f})\n")

print(f"{'true lift':>10}  {'rule':<34}{'declares a winner':>18}{'users per arm when stopped':>28}")
for lift in (0.0, 0.02, 0.03):
    z = z_paths(lift)
    for rule, crossed in (("one test at the end", np.abs(z[:, -1:]) > fixed_z),
                          ("stop at first p < 0.05 (peeking)", np.abs(z) > fixed_z),
                          ("stop at the corrected boundary", np.abs(z) > boundary)):
        hit = crossed.any(axis=1)
        first = np.where(hit, crossed.argmax(axis=1), crossed.shape[1] - 1)
        users = np.where(hit, (first + 1) * LOOK_EVERY, LOOKS * LOOK_EVERY)
        if rule == "one test at the end":
            users = np.full(len(z), LOOKS * LOOK_EVERY)
        print(f"{f'+{lift * 100:.0f} pts':>10}  {rule:<34}{hit.mean():>18.1%}{users.mean():>28,.0f}")
```

Output from our run:

```text
looks: every 200 users per arm, 50 looks; corrected boundary |z| > 2.81 (instead of 1.96)

 true lift  rule                               declares a winner  users per arm when stopped
    +0 pts  one test at the end                             4.7%                      10,000
    +0 pts  stop at first p < 0.05 (peeking)               32.3%                       7,563
    +0 pts  stop at the corrected boundary                  4.2%                       9,707
    +2 pts  one test at the end                            87.4%                      10,000
    +2 pts  stop at first p < 0.05 (peeking)               94.0%                       3,347
    +2 pts  stop at the corrected boundary                 72.1%                       6,280
    +3 pts  one test at the end                            99.8%                      10,000
    +3 pts  stop at first p < 0.05 (peeking)               99.9%                       1,795
    +3 pts  stop at the corrected boundary                 98.0%                       3,563
```

With no real difference, a single test at the end declared a winner in 4.7% of experiments, close to the
5% it promises. Peeking at every look and stopping at the first p < 0.05 declared a winner in 32.3%:
nearly a third of experiments on two identical versions "found" one better. Each look is another chance
for noise to cross the line, and 50 chances add up. The corrected boundary, |z| > 2.81 instead of 1.96,
brought false winners back to 4.2%.

Monitoring continuously is not free, but it is not wasteful either. With a real gain of 2 points, the
corrected rule detected it in 72.1% of experiments against 87.4% for the single test at 10,000 users,
but it stopped after 6,280 users per arm on average. With a gain of 3 points, it detected 98.0% after
3,563 users on average, about a third of the fixed test's sample. Peeking looks faster still, but its
speed is
bought with the 32.3% of false winners. Experimentation platforms implement the corrected approach as
**group-sequential designs** (boundaries fixed in advance for a planned number of looks; the constant
boundary used here is of the kind Pocock proposed, while O'Brien and Fleming's boundaries are strict early
and close to 1.96 at the end) or as **always-valid** p-values that may be checked at any time. Use one,
or look only once.

Two cautions specific to LLM features. Novelty effects are strong: users try a new feature more in its
first days, so run tests over whole weeks. And thumbs-up rates are measured on the few users who click,
who are not typical; pair them with an implicit metric that covers everyone.

> [!WARNING]
> **Common mistakes**
> - **Monitoring only latency and errors.** A system can be fast, available and wrong.
> - **Judging every request inline.** It adds latency and cost; judge a sample asynchronously.
> - **Trusting an uncalibrated judge on new traffic.** Re-check it against human labels regularly.
> - **Drift alarms without thresholds from drift-free data.** They fire on noise.
> - **Stopping an A/B test at the first significant look.**
> - **Randomizing by request.** One user sees both versions, and outcomes are not independent.
> - **Online failures that never reach the golden set.** The same bug returns in the next release.

> [!IMPORTANT]
> **Interview focus:** "How do you evaluate an LLM system in production?" Operational metrics on every
> request; explicit and implicit feedback; calibrated judges and detectors on a deliberate sample of
> traces, run asynchronously with privacy controls; label-free drift detection on input embeddings with
> thresholds from drift-free windows; A/B tests randomized by user, sized in advance, and analyzed with a
> sequential method or a single planned look; and every failure found online added to the golden set.

> **Key takeaways**
> - Combine operational metrics, explicit and implicit feedback, judged samples, safety signals and drift
>   statistics.
> - Judge a deliberate sample of traces asynchronously, with calibrated judges and privacy controls.
> - Set drift thresholds on drift-free windows; changes of form are easier to detect than changes of topic
>   (word problems were flagged from 5% of the traffic, new topics in the old form clearly only at 40%).
> - Randomize A/B tests by user and size them in advance.
> - Peeking 50 times turned a 5% false positive rate into 32.3%; a corrected boundary restored it.

---

## 12.18 From Development to Production: a Walkthrough

> **In plain words.** This section follows one change, a better prompt for billing questions, from idea to
> production through every stage of the chapter, and shows the record each stage leaves.

This section follows one change through every stage of the chapter, to show how the pieces fit
together. The change is ordinary: the team behind the assistant service of Chapter 11 wants to answer
billing questions better. They will rewrite the system prompt's billing instructions and, since a newer
model has appeared, consider switching models. Each step names the section that explains it and the
artifact it leaves behind.

```mermaid
flowchart TB
    A["1. Frame the change<br/>metric, guardrails, margin"] --> B["2. Golden set<br/>new billing items, hashed"]
    B --> C["3. Develop on the dev split<br/>held-out set untouched"]
    C --> D["4. Offline evaluation<br/>tracked run, per-item results"]
    D --> E["5. Release gate in CI<br/>paired, slices, must-pass"]
    E --> F["6. Build once<br/>image digest, prompt version"]
    F --> G["7. Staging and smoke test"]
    G --> H["8. Shadow, then canary"]
    H --> I["9. A/B test<br/>sequential boundary"]
    I --> J["10. Promote<br/>move alias, record the run"]
    J --> K["11. Monitor<br/>judged samples, drift, feedback"]
    K -->|"failures become test items"| B
    H -->|"guardrail breached"| R["Roll back<br/>previous digest or alias"]
    I -->|"guardrail breached"| R
```

*Figure 12.3 — One change from idea to production. Each arrow is a decision that leaves a record; the
loop from monitoring back to the golden set is what makes the next release safer than this one.*

**1. Frame the change (§12.1, §12.9).** Before touching the prompt, the team writes down the hypothesis
("billing answers resolve more conversations"), the primary metric (task success on billing questions,
judged against reference answers), the guardrails (overall quality not worse by more than 2 points;
faithfulness, refusal rate, cost and latency within stated margins) and the gate policy: superiority on
the billing slice, non-inferiority elsewhere. Writing the margin down now prevents choosing it after
seeing the result.

**2. Extend the golden set (§12.3).** The team expects a large gain on billing, 10 points or more. The
current set has 40 billing questions; by the formula of §12.3, with the 16.6% disagreement rate measured
there, 40 paired items detect a gain with 90% power only if it is about 20 points or more. The team adds
160 questions, which brings the detectable gain to about 9 points. They come from production traces with
negative feedback and from support tickets; the team removes personal data, has two annotators label them
and adjudicates
disagreements, and runs the contamination checks of §12.3 against the few-shot examples in the prompt.
The new set version gets a content hash.

**3. Develop on the dev split (§12.3).** Prompt iterations are scored only on the development split. The
held-out split is run once, at the end, so that the reported number is not the best of many tries (the
Chapter 4 example of §12.3 showed the best-on-dev prompt losing on test).

**4. Evaluate offline (§12.4–12.8, §12.10).** Each candidate (new prompt with the current model; new
prompt with the new model) gets a tracked run: model ID, prompt version from the registry, dataset hash,
judge model and judge prompt version, per-item results. The judge was validated against human labels on
this task (§12.5); faithfulness to retrieved documents is checked with a detector (§12.8); costs and
latencies are logged with the scores.

**5. Gate in CI (§12.9, §12.11).** The pull request that changes the prompt template triggers the
workflow: fast tests with a scripted model, then the evaluation and the gate. The new model wins on
billing but loses 6 points on one small slice, refund policy questions, with five items broken, so the
slice rule blocks it. The new prompt with the current model passes. The team merges that, and opens an
issue for the model switch with the gate's report attached.

**6. Build once (§12.10, §12.12).** The merge builds one image, pushes it and records its digest. The
prompt version is registered; the `production` alias does not move yet.

**7. Staging and smoke test (§12.11, §12.13–12.15).** The digest is deployed to staging with the
production configuration. A smoke evaluation of 30 golden items goes through the deployed service's API,
which catches the class of mistakes no offline run can: a wrong model ID in the environment's
configuration, a missing permission on the model resource, a template rendered differently.

**8. Shadow, then canary (§12.2).** In shadow mode, the new version receives a copy of production traffic
and its answers are judged but not shown. Then a canary serves 5% of users; error rates, latency and
judged faithfulness are compared with the current version. A guardrail breach here means rolling back,
which is redeploying the previous digest or moving the alias back: one command, rehearsed beforehand.

**9. A/B test (§12.17).** With the canary healthy, users are randomized between versions, by user, with a
sample size from §12.3 and a sequential boundary fixed in advance, so that the daily dashboard can be
watched without inflating false positives.

**10. Promote (§12.10).** The CI job that moves the `production` alias records the A/B result and the
evaluation run that justified the promotion. Anyone can later answer "why is this version live?"

**11. Monitor and close the loop (§12.17).** Sampled traces are judged daily, drift statistics are
tracked, and every failure found (a billing question answered from an outdated policy, for example)
becomes a new golden-set item and a regression test, so the next release is checked against it.

A release leaves a record like this one, stored with the deployment:

```yaml
release: assistant 1.5.0
image: registry.example.com/assistant@sha256:…          # the digest that was evaluated
model: claude-haiku-5-5                                  # unchanged in this release
prompt: prompts:/assistant-system/7                       # was version 6
golden_set: v14 (sha256:…), 1,240 items, 200 billing
offline_run: <tracking run ID>                            # per-item results, judge version
gate: PASS (billing superiority; non-inferiority elsewhere; no slice rule; must-pass 25/25)
canary: 5% for 48 h, guardrails within limits
ab_test: <experiment ID>, stopped at the sequential boundary
approved_by: <name>, <date>
rollback: redeploy assistant@sha256:… with prompts:/assistant-system/6
```

The values in angle brackets and the counts are placeholders; the structure is the point. Every field
answers a question someone will ask during an incident.

> [!WARNING]
> **Common mistakes**
> - **Skipping straight from offline evaluation to 100% of traffic.** Staging, canary and A/B test each
>   catch a different class of problem.
> - **Changing the prompt and the model in one release.** When the result moves, nobody knows why.
> - **A rollback that has never been rehearsed.**
> - **No release record.** Six months later nobody can say what was evaluated before it shipped.

> [!IMPORTANT]
> **Interview focus:** "Walk me through shipping a prompt or model change." Frame the hypothesis, metric,
> guardrails and margin first; extend the golden set for the affected slice; iterate on a dev split; run
> tracked offline evaluations with validated judges; gate in CI on paired, per-slice and must-pass checks;
> build one image and deploy it by digest through staging, shadow and canary to an A/B test with a
> sequential analysis; promote by moving an alias with a record of why; monitor sampled traces and drift;
> and feed failures back into the golden set.

> **Key takeaways**
> - Frame the hypothesis, metric, guardrails and margin before any work.
> - Extend the golden set for the affected slice, sized by power.
> - Gate in CI, build once, deploy by digest through staging, shadow, canary and an A/B test.
> - Change one thing per release, so a moved metric has one explanation.
> - Keep a release record that answers the questions an incident will ask.

---

## Revision Sheet

**The mental model.** A score is a measurement, not a fact. It has an error bar (sample size and
pairing), a ruler (the metric or judge, which needs its own validation), a subject (exactly which
versions of prompt, model, data and code produced it) and a scope (the slices it covers). A release is a
decision made from such measurements by rules fixed in advance, recorded with the evidence, and
followed by monitoring that feeds failures back into the measurement.

**Decision rules.**

| If… | Then… | See |
|---|---|---|
| You build an evaluation set | Slices, must-pass items, double-labeled agreement, contamination checks, a dev/held-out split | §12.3 |
| You need its size | Power for the smallest change that matters, with a paired test; effect-size rules for small slices | §12.3, §12.9 |
| The answer is closed | Exact or programmatic checks; no judge needed | §12.4 |
| The answer is open | A judge with a rubric, validated against people, both orders for pairwise | §12.4, §12.5 |
| The feature uses retrieval | Retrieval metrics and faithfulness separately from correctness | §12.6, §12.8 |
| A change claims an improvement | Superiority: the paired interval above zero | §12.9 |
| A change trades quality for cost or speed | Non-inferiority with a margin fixed before the run | §12.9 |
| Outputs are sampled | Measure run-to-run noise before reading a difference | §12.9 |
| You report any result | Log every version and per-item results | §12.10 |
| A pull request comes from a fork | No secrets; a required check that fails if the evaluation did not run | §12.11 |
| You deploy | One image, by digest, through staging, canary and an A/B test | §12.11, §12.18 |
| Pods hold streams | Grace period > `preStop` delay + drain time; exec-form start command | §12.12, §12.13 |
| You choose a GPU | Bandwidth for single-stream speed, memory after weights for concurrency | §12.16 |
| You watch an A/B test daily | A sequential boundary, or a single planned look | §12.17 |

**Numbers worth remembering** (from the chapter's runs: the directions carry over, the exact values
belong to these datasets).

- The 13-gram rule could check 16 of 500 short TREC questions; 11 were exact duplicates of training
  questions, and a nearest-neighbor model was right on 11 of the 12 near-duplicates (§12.3).
- At 500 items, a paired test detected a 3-point gain 34% of the time and an unpaired test 6%; about
  2,000 items give 90% power (§12.3).
- Exact match, token F1 and ROUGE-L ranked a correct answer above a wrong one in 0 of 8 pairs, cosine
  similarity in 1, NLI entailment in 8 (§12.4).
- GPT-4 agreed with MT-Bench experts on 85.6% of votes without ties, two experts with each other on 82.7%;
  GPT-4 changed 15.8% of its verdicts when the answers were swapped (§12.5).
- A 0.5B model as the RAGAS faithfulness judge: AUROC 0.55 against expert labels, 3 of 40 answers
  unscored, 78 s per answer (§12.6).
- Hallucination detectors on RAGTruth: HHEM-2.1-Open reached AUROC 0.88 on questions and 0.81 on summaries
  at 1.1 s per answer; a 0.5B Yes/No judge stayed at chance on all three tasks (§12.8).
- A candidate 3.4 points worse overall (interval −7.0 to +0.2) lost 8 of 9 abbreviation answers; Holm's
  correction missed that slice (p = 0.053) and the slice rule caught it (§12.9).
- Five sampled runs of one unchanged system scored 0.500 to 0.525; three greedy runs were identical
  (§12.9).
- actionlint caught 4 of 5 planted workflow mistakes and the schema 1; the one both missed silently
  skipped the evaluation (§12.11).
- A laptop CPU read memory at 31.8 GB/s on six threads (4.0 on one, with NumPy); Qwen2.5-0.5B decoded at
  49% of the bandwidth bound, and batch 64 gave 6.9× the tokens per second of batch 1 (§12.16).
- Drift statistics flagged a new form of question from 5% of the traffic; a new topic in the familiar
  form stood out clearly only at 40% (§12.17).
- Peeking at an A/B test 50 times declared a winner in 32.3% of experiments with no real difference; a
  corrected boundary, 4.2% (§12.17).

**The mistakes that cost the most.**

1. Reporting a score without its interval, or comparing versions without pairing (§12.3).
2. Trusting a judge, RAGAS metric or hallucination detector that was never checked against people on
   your task (§12.5–12.8).
3. Gating on "not significantly worse", or only on the overall score (§12.9).
4. Logging means without per-item results and versions (§12.10).
5. A required CI check that can be skipped, or secrets exposed to forked pull requests (§12.11).
6. A grace period shorter than the time streams need to finish (§12.13).
7. Stopping an A/B test at the first significant look (§12.17).

**Test yourself.**

1. Your evaluation set has 300 items and versions disagree on 10% of them. Can it detect a 2-point gain?
   (§12.3)
2. Why can BLEU or ROUGE prefer a wrong answer to a right one? (§12.4)
3. How would you show that your judge has no position bias? (§12.5)
4. A slice of nine items lost eight answers, and the corrected test is not significant. Ship? (§12.9)
5. Why does a skipped CI job not block a merge, and how do you make it block? (§12.11)
6. Estimate the decode speed of a 15 GB model on a GPU with 3.35 TB/s, and say why real speed is lower.
   (§12.16)

---

## 12.19 Hands-On Labs

The labs turn the chapter's listings into practice on your own task. All of them run on a laptop CPU;
Lab 12.4 needs a free GitHub account, and Lab 12.5 a local Kubernetes cluster created with kind or
minikube. Use a cluster you created for the lab, never one that other work depends on.

### Lab 12.1 — A golden set for your own task (90 minutes)

**Goal:** build an evaluation set that can actually detect the changes you care about.

1. Pick a task from an earlier chapter: the RAG assistant of Chapter 6, the agent of Chapter 9, or a
   classification task of your own. Write down the three slices that matter most and one must-pass
   behavior.
2. Collect 150 items: 50 from real or realistic usage, 50 written to cover the slices, and 50 hard cases
   (ambiguous questions, unanswerable ones, adversarial ones). Record each item's source and slice in the
   format of §12.3.
3. Label 40 items twice, a day apart or with a colleague, and compute the agreement. Rewrite the labeling
   guide for the disagreements and label the rest.
4. Adapt `contamination.py` to check your items against your few-shot examples and any data you tuned on.
5. Run `sample_size.py` with your baseline accuracy and an estimate of the disagreement rate between two
   versions. How large a gain can your set detect with 80% power?

**Deliverable:** the dataset with a content hash, the labeling guide, the agreement rate, the
contamination report, and the smallest detectable gain.

### Lab 12.2 — Validate a judge before you trust it (90 minutes)

**Goal:** measure how far an LLM judge agrees with people on your task, and how biased it is.

1. Take 60 pairs of answers to the same questions from two systems (two prompts or two models) and judge
   each pair yourself, blind to which system produced which answer.
2. Write a pairwise judge prompt with explicit criteria (§12.5). Run it on every pair twice, with the
   order of the answers swapped.
3. Report the judge's agreement with you, the share of pairs where its verdict flips with the order, and
   how often it prefers the longer answer, compared with how often you did. Use `judge_bias.py` as the
   template.
4. Improve the judge (criteria, a reference answer, a rubric of points) and measure again on the same
   pairs. Then label 30 new pairs to check that the improvement holds on data you did not tune on.

**Deliverable:** a table of agreement, position flips and length preference for each judge version, and
a decision on whether the judge can gate releases.

### Lab 12.3 — A regression suite with a gate (60 minutes)

**Goal:** turn two evaluation runs into a release decision.

1. Run two versions of your Lab 12.1 system on the golden set and save per-item results in the format of
   `ci_demo/evals/baseline.json`.
2. Run `regression_suite.py` on them under the three policies of §12.9, and `gate.py` with a margin you
   choose before looking.
3. Make the candidate fail exactly one must-pass item, then break three items of your smallest slice;
   confirm that the gate reports each reason.
4. Run the baseline twice more without changes and measure how many items change their result. Is your
   margin larger than that noise?

**Deliverable:** the gate's report for each case and a one-paragraph justification of the margin.

### Lab 12.4 — CI that blocks a bad pull request (90 minutes)

**Goal:** run the chapter's CI workflow on GitHub and see it protect a branch.

1. Create a repository from `ci_demo/`. In the repository settings, create an environment named
   `evaluation` with your Anthropic API key as the secret `ANTHROPIC_API_KEY`, and require the check
   `required` on the `main` branch.
2. Commit `evals/baseline.json` from a run of `run_eval.py` on `main`. Lower costs by evaluating a sample
   of 100 questions if you wish, and adjust the gate's slice rule to the smaller slices.
3. Open a pull request that damages the prompt (for example, remove the word "abbreviation" from the
   instruction). Watch the evaluation run, the job summary, and the blocked merge.
4. Plant mistake 5 of `lint_mistakes.sh` in a branch and open a pull request. What does the `required`
   check do, and what would have happened without it?
5. Add actionlint as a step of the `test` job.

**Deliverable:** links to the blocked and the passing pull requests, and the gate's summary from each.

### Lab 12.5 — Rolling updates with streams in flight (90 minutes)

**Goal:** see graceful termination work, and see it fail.

1. Create a local cluster (`kind create cluster` or `minikube start`). Build the image of §12.12, load it
   into the cluster, and point the Deployment's `image` at it. Run a Redis pod and Service inside the
   cluster, create the ConfigMap `assistant-config` with `ASSIST_PROVIDER=fake` (the default fake model of
   Chapter 11, so no provider key is needed) and `ASSIST_REDIS_URL` pointing at that Redis, and create the
   Secret `assistant-secrets` with any placeholder value. Then apply the manifests of §12.13.
2. Open ten long streaming requests through `kubectl port-forward`, then trigger a rollout
   (`kubectl rollout restart deployment/assistant`). Record which streams completed.
3. Set `terminationGracePeriodSeconds` to 30 and repeat. Then remove the `preStop` hook and repeat.
4. Delete one pod while a stream is open and watch the PodDisruptionBudget's status during a
   `kubectl drain` of the node (on a multi-node kind cluster).

**Deliverable:** a table of streams completed and cut for each configuration, explained with the
termination sequence of §12.13.

### Lab 12.6 — Drift and A/B tests on your traffic (60 minutes)

**Goal:** calibrate a drift monitor and an A/B test plan for your own system.

1. Replace TREC in `drift_monitor.py` with a sample of your own inputs, and SQuAD and GSM8K with two
   plausible shifts: a new customer's questions and a new language or format. At which share does each
   shift raise an alarm, and how many false alarms do drift-free windows produce?
2. In `ab_peeking.py`, set the baseline rate and the number of users per day from your product. Replace
   the constant boundary with an O'Brien–Fleming-style boundary (high early, close to 1.96 at the end) and
   compare false positive rate, power and average users for both.

**Deliverable:** the chosen alarm thresholds and a written A/B test plan: metric, guardrails, sample
size, looks and boundary.

### Lab 12.7 — Measure the roofline on your hardware (45 minutes)

**Goal:** predict decode speed from bandwidth and check the prediction.

1. Run `decode_roofline.py`. Then load the model in BF16 or float16 and predict the new time per token
   before measuring it.
2. If you have a GPU (or a free notebook GPU), measure its bandwidth with a large tensor copy and repeat
   the comparison there, including the batch sweep.
3. From your measurements, estimate the cost per million output tokens at batch sizes 1 and 16 for the
   hourly price of that machine.

**Deliverable:** predicted versus measured time per token for each setting, and the two cost estimates.

---

## 12.20 Knowledge Checkpoint

Answer each question before expanding the solution.

<details>
<summary><strong>1.</strong> Name three ways LLMOps differs from classic MLOps, and one practice that carries over unchanged.</summary>

Most changes are prompts, retrieval settings or a provider's model rather than retraining; outputs are
open text without a single correct answer, so evaluation needs judges, references or human review; and
behavior can change without any change on your side, when a provider updates a model or the corpus
grows. Versioning everything, reproducible evaluation runs and staged releases carry over unchanged
(§12.1).
</details>

<details>
<summary><strong>2.</strong> What does each stage of a staged release (offline evaluation, shadow, canary, A/B test) catch that the previous one cannot?</summary>

Offline evaluation catches quality changes on the questions you chose. Shadow mode runs the new version
on real traffic without showing its answers, which catches failures on questions nobody anticipated and
operational problems under real load. A canary shows the new version to a small share of users, which
catches what only real users reveal, such as their reactions and follow-up behavior, while limiting the
damage. An A/B test measures the effect on user outcomes with enough users to decide (§12.2).
</details>

<details>
<summary><strong>3.</strong> Why is a 13-gram overlap check not enough to detect test-set contamination for short questions, and what did the chapter use instead?</summary>

Most TREC questions are shorter than 13 words, so only 16 of the 500 test questions could be checked at
all, and none were flagged. Exact duplicates, Jaccard near-duplicates and a nearest-neighbor label
check found what the n-gram rule missed: 11 test questions appear verbatim in the training split (one
with a different label), 12 have a near-duplicate at a Jaccard similarity of 0.7 or more, and on those
12 a nearest-neighbor classifier was right 11 times, against 72.3% on clean items (§12.3).
</details>

<details>
<summary><strong>4.</strong> Two prompt versions are compared on the same 500 questions. Why does a paired test detect a 3-point gain far more often than an unpaired one?</summary>

The unpaired test treats the two scores as independent samples, so its variance includes the
difficulty of every question. The paired test looks only at the questions on which the versions
disagree, about 17% of them in the chapter's data, which removes the variation that both versions
share. In the simulation of §12.3, at 500 items the paired test detected a 3-point gain 34% of the time
and the unpaired test 6% of the time; about 2,000 items are needed for 90% power with pairing.
</details>

<details>
<summary><strong>5.</strong> Why should prompts be developed on one split and reported on another?</summary>

Choosing the best of many prompts on a split selects for that split's noise as well as for real
quality, so the winner's score is optimistic. In Chapter 4's data, the prompt that was best on the
development split scored 0.633 there and 0.626 on the test split, while the median prompt scored 0.660
on test: the selection had picked noise (§12.3).
</details>

<details>
<summary><strong>6.</strong> A correct answer is reworded and a wrong answer differs from the reference by one token. How do exact match, ROUGE-L, embedding cosine and NLI entailment rank them?</summary>

Exact match scores both 0. ROUGE-L and token F1 score the one-token error higher, because it shares
almost every token with the reference. Embedding cosine similarity also tends to prefer it, because the
sentences are nearly identical in content words. Only the NLI entailment score, which checks whether the
reference answer follows from the question plus the candidate answer, put the correct answer above the
wrong one in all 8 pairs of §12.4. Lexical and embedding metrics measure similarity, not truth.
</details>

<details>
<summary><strong>7.</strong> Name three biases of LLM judges and a countermeasure for each.</summary>

Position bias: in pairwise comparisons, judges favor one position; judge each pair twice with the order
swapped and count only consistent verdicts. Verbosity bias: judges favor longer answers; state in the
criteria that length is not merit, and measure the judge's length preference against people's.
Self-preference: a judge favors outputs of its own model family; use a judge from another family, or
check agreement with people separately for each system being compared (§12.5).
</details>

<details>
<summary><strong>8.</strong> What does RAGAS's Faithfulness metric compute, and why can its score be wrong even when the formula is right?</summary>

It asks an LLM to split the answer into statements and then to decide, for each, whether the retrieved
context supports it; the score is the supported share. Every step is a judgment by the LLM, so a weak or
uncalibrated judge produces wrong statements and wrong verdicts. The metric is only as good as its judge,
which must be validated against human labels on your data like any other judge (§12.6).
</details>

<details>
<summary><strong>9.</strong> Distinguish a faithfulness hallucination from a factuality hallucination, and say which one a RAG system's detector can check.</summary>

A faithfulness hallucination contradicts or goes beyond the source the model was given; a factuality
hallucination contradicts the world. A detector that compares the answer with the retrieved documents,
such as an NLI model or a fine-tuned hallucination classifier, checks faithfulness. Factuality needs
external knowledge or retrieval of evidence, and a faithful answer can still be false if the source is
wrong (§12.8).
</details>

<details>
<summary><strong>10.</strong> In §12.9, the abbreviation slice lost eight of its nine correct answers, yet the Holm-corrected test did not flag it. Why, and what rule catches it?</summary>

With nine items, even a near-total collapse barely reaches significance: eight broken and none fixed
gave p = 0.013, and Holm's correction for six slices raised it to 0.053, just above 0.05. A rule on the
size of the loss, such
as "a fall of 20 points or more with at least three items broken", does not depend on significance and
catches it. Small slices need effect-size rules; significance alone protects only large slices.
</details>

<details>
<summary><strong>11.</strong> Why must an evaluation run log per-item results and not only the mean?</summary>

The next candidate must be compared with this run by a paired test, which needs each item's result in
both runs. Per-item results also show which items broke, feed the slice rules of the gate, and let
anyone check a reported mean later (§12.10).
</details>

<details>
<summary><strong>12.</strong> A workflow skips its evaluation job for pull requests from forks. What can go wrong if that job is the required check, and how does the chapter's workflow prevent it?</summary>

GitHub reports a job skipped by its `if:` condition as successful, so a required check that is skipped
does not block the merge: forks' pull requests, or every pull request after a typo in the condition,
would merge unevaluated. The chapter's workflow adds a final `required` job that always runs and fails
unless the evaluation job ran and passed, and branch protection requires that job instead (§12.11).
</details>

<details>
<summary><strong>13.</strong> Why does the Dockerfile use the exec form of `CMD`, and what Kubernetes setting must agree with the application's shutdown timeout?</summary>

The exec form starts uvicorn as the container's main process, so it receives SIGTERM and can drain open
streams; the shell form wraps it in a shell that does not forward the signal. In Kubernetes,
`terminationGracePeriodSeconds` must exceed the `preStop` delay plus the application's drain time (10 s
plus 60 s in the chapter, so 90 s), or long answers are cut off during every rollout (§12.12, §12.13).
</details>

<details>
<summary><strong>14.</strong> Why is the decode phase of a 7B model on one GPU limited by memory bandwidth, and what raises throughput?</summary>

Each decode step reads every weight to produce one token per sequence, about 2 operations per 2 bytes
in BF16, far below the GPU's ridge point of hundreds of operations per byte. The bound at batch size 1 is
bandwidth divided by the weights' size, about 220 tokens per second for 15.2 GB on an H100 SXM.
Batching more sequences into each step, quantizing the weights, and leaving memory for a larger KV cache
raise throughput (§12.16).
</details>

<details>
<summary><strong>15.</strong> What happens to the false positive rate of an A/B test if you check it after every 200 users and stop at the first p < 0.05?</summary>

In the simulation of §12.17, with no real difference, it declared a winner in 32.3% of experiments
instead of about 5%, because each look is another chance for noise to cross the threshold. A boundary
corrected for the number of looks (|z| > 2.81 for 50 looks there), a group-sequential design, or
always-valid p-values keep the error rate at 5% while allowing early stopping.
</details>

---

## 12.21 Interview Questions

These are representative questions of the kind asked in GenAI engineering, MLOps and system design
interviews, with model answers. The full question bank is in
[Interview Preparation](Interview_Preparation/README.md).

**Q1. How would you evaluate an LLM feature before launch?** *(Easy)*
Build a golden set from realistic and hard cases with slices and must-pass items; choose metrics that fit
the task (exact checks for structured outputs, references or a validated judge for open text, grounding
checks for RAG); run the current and candidate versions on it with per-item results; compare them with a
paired test and per-slice rules; and add human review of a sample. Then stage the release: shadow,
canary, A/B test (§12.2–12.9).
*Follow-up:* What if you have no labeled data? (Start with 50 to 100 hand-written cases covering the main
slices and failure modes, label them carefully, and grow the set from production traces.)

**Q2. How large should an evaluation set be?** *(Medium)*
Large enough to detect the smallest change you care about with the power you need, which depends on the
disagreement rate between versions more than on accuracy. With a paired test and about 17% disagreement,
500 items detect a 3-point change only about a third of the time; about 2,000 are needed for 90% power.
Small slices need effect-size rules because they will never reach significance (§12.3, §12.9).
*Follow-up:* How do you cut the cost of a 2,000-item run? (A small subset on every push and the full set
before merge; cached outputs for unchanged components; batch APIs for nightly runs.)

**Q3. When can you trust an LLM-as-a-judge?** *(Medium)*
When it has been validated against human labels on your task and your data, with agreement close to the
agreement between people, and its known biases measured: position (swap the order and require consistent
verdicts), length, and self-preference. Keep the judge model and prompt versioned, report judged scores
with intervals, and re-validate on fresh traffic periodically (§12.5).
*Follow-up:* Pairwise or pointwise? (Pairwise for comparing versions, because relative judgments are
more consistent; pointwise with a rubric for monitoring a single system over time.)

**Q4. What does RAGAS measure, and what are its limits?** *(Medium)*
Mostly judged metrics for RAG: reference-free ones, such as faithfulness of the answer to the
retrieved context and answer relevancy to the question, which can run on live traffic; and
reference-based ones, such as context recall and factual correctness, which need a golden set. Most are
chains of LLM judgments, so its quality is the judge's quality; scores from different judge models or
library versions are not comparable; and the metrics cost several model calls per item. Use them as
signals validated against human labels, not as ground truth (§12.6).
*Follow-up:* Which RAGAS metric would you gate on first? (Faithfulness, because unsupported claims are
the costliest RAG failure, after validating it on a labeled sample.)

**Q5. How do you detect hallucinations in production?** *(Hard)*
Separate faithfulness (unsupported by the given sources) from factuality (false in the world). For
faithfulness in RAG, run a grounding detector, such as an NLI model, a fine-tuned classifier like HHEM or
MiniCheck, or a validated LLM judge, over sampled traces or inline for high-risk answers, and act on the
score: show citations, abstain, or route to a person. Without sources, sampling-based consistency checks
(SelfCheckGPT) and semantic entropy flag uncertain answers. Validate detectors on labeled data from your
domain, because their accuracy varies by task (§12.8).
*Follow-up:* Inline or offline? (Inline only where the risk justifies the latency; otherwise asynchronous
on a sample, feeding dashboards and the golden set.)

**Q6. Design a release gate for prompt and model changes.** *(Hard)*
Must-pass items first, then a paired comparison of the primary metric against production with a policy
fixed in advance (superiority for claimed improvements, non-inferiority with a margin otherwise), then
per-slice rules based on the size of the loss with a minimum number of broken items, then guardrail
metrics (faithfulness, safety, cost, latency), all run on the artifact that will serve. The gate reports
every reason it blocks and runs in CI on every pull request (§12.9, §12.11).
*Follow-up:* What margin would you choose? (One justified by the business before seeing results, and
larger than the run-to-run noise measured on unchanged versions.)

**Q7. Your evaluation score dropped 2 points overnight with no code change. What do you check?**
*(Medium)*
Whether anything did change: the provider's model behind an alias, library versions, the retrieval
index, the evaluation set or the judge. Then the noise: repeated runs of the same version, because
sampled outputs and judges vary. Then the per-item results: which items flipped, and whether they share a
slice. Pinned model IDs, locked dependencies, hashed datasets and versioned judges make this a short
investigation (§12.9, §12.10).

**Q8. How do you version an LLM application?** *(Easy)*
Code, prompts and configuration in git or in a prompt registry with numbered versions and aliases;
models, datasets, indexes and images by immutable identifiers (revision hashes, content hashes,
digests); and one tracked run per evaluation with every version that produced it and per-item results.
Promotion moves an alias only through the gate, with a record of the run that justified it (§12.10).

**Q9. Describe a CI/CD pipeline for an LLM service.** *(Medium)*
On every push, fast deterministic tests with a scripted model and no secrets. On pull requests, the
evaluation set against the real model with the key held in a protected environment, then the gate;
forks get no secrets, and a final required job fails if the evaluation did not run. On merge, one image
built and pushed by digest; staging with a smoke evaluation; canary and A/B test; cloud credentials
through OIDC rather than stored keys; actions pinned to commit SHAs (§12.11).
*Follow-up:* Why not use `pull_request_target` to give forks the secret? (It runs the workflow with the
base repository's secrets; checking out the fork's code under it hands them to the fork's author.)

**Q10. What goes into a production Dockerfile for a Python LLM service?** *(Easy)*
A base image pinned by digest; a multi-stage build that installs locked dependencies before copying code;
no secrets, environment-specific settings or state in the image; a non-root numeric user; an exec-form
start command with graceful shutdown; one process per container; and for model servers, CPU or GPU
libraries as the hardware requires (§12.12).

**Q11. How would you run a self-hosted 7B model on Kubernetes?** *(Hard)*
A Deployment of the inference server's official image (vLLM, for example) requesting one
`nvidia.com/gpu` on a tainted GPU node pool, with a toleration; a persistent volume for the model cache;
a long startup probe; liveness on the server's health endpoint and readiness on an endpoint that proves
it can generate; `Recreate` or a rollout that does not need a spare GPU; and autoscaling on queue
length or KV-cache usage rather than GPU utilization. Size the GPU for the weights plus the KV cache your
concurrency needs (§12.13, §12.16).
*Follow-up:* How do you avoid cold starts hurting users? (A minimum replica count, pre-pulled images and
cached weights on nodes, and scaling ahead of predictable peaks.)

**Q12. Your streaming service drops connections during every deployment. Why?** *(Medium)*
The pod is killed before its streams finish: the termination grace period is shorter than the drain
time, the application does not handle SIGTERM (often because a shell-form start command swallows it),
or traffic still arrives after shutdown begins because there is no `preStop` delay. Fix the sequence:
`preStop` sleep, SIGTERM to the application, drain with a timeout, and a grace period longer than both;
check the load balancer's idle timeout too (§12.12, §12.13).

**Q13. Bedrock, Foundry or the provider's API directly?** *(Medium)*
Decided by where data may go, how billing and quotas are managed, identity integration, and features.
Cloud platforms bring IAM or Entra identities instead of keys, the cloud's billing and compliance
boundary, and regional options; the provider's own API usually gets new features first, and some
features are missing on each platform. Check the feature list, model IDs (inference profiles on Bedrock
runtime, deployment names on Foundry), quotas and regional pricing before committing (§12.14, §12.15).

**Q14. GPU or CPU for inference?** *(Medium)*
Decode at small batch sizes is bound by memory bandwidth, so single-stream speed is roughly bandwidth
divided by the weights' size, and data-center GPUs read memory far faster than CPUs: 3.35 TB/s on an
H100, about a hundred times the 31.8 GB/s measured on a laptop CPU in §12.16. CPUs suit small
models (embeddings, rerankers, classifiers, quantized models of a few billion parameters) and offline
work; GPUs suit interactive LLMs and high concurrency. Cost depends on the utilization you achieve, not
on peak specifications (§12.16).
*Follow-up:* Why does batching help so much? (Each step reads the weights once for every sequence in the
batch, so throughput rises almost linearly until compute or KV-cache reads dominate.)

**Q15. How do you know whether production traffic has drifted away from your evaluation set?** *(Hard)*
Compare input embeddings of each day's traffic with the evaluation set: a classifier two-sample test, the
shift of the mean embedding, and the share of novel inputs, each with thresholds set on drift-free
windows. Changes in form are easy to detect; changes in topic within a familiar form can be invisible to
generic embeddings, so pair drift statistics with judged quality on sampled traces and per-slice
monitoring (§12.17).

**Q16. A product manager checks an A/B test daily and wants to stop when it turns significant. What do you
say?** *(Easy)*
That stopping at the first significant look inflates false positives several-fold: in the chapter's
simulation, from 5% to 32% with 50 looks. Either fix the sample size and look once, or use a sequential
design with boundaries corrected for the looks, which still allows stopping early when the effect is
real (§12.17).

---

## 12.22 Exercises

1. **Power by hand.** Two versions disagree on 12% of 800 paired items. Using the formula of §12.3, what
   gain can a paired test detect with 80% power at α = 0.05? How many items would you need to detect 2
   points? Check both answers with `sample_size.py` (§12.3).
2. **Template siblings.** In `contamination.py`, list the test questions with a near-duplicate at a
   Jaccard similarity between 0.5 and 0.7. Classify each pair as a leak or a sibling, and argue for the
   threshold your product needs (§12.3).
3. **A metric that rewards the wrong answer.** Add a third case to `metric_demo.py` from your own domain,
   with two correct answers worded differently and two wrong answers close to the reference. Which metrics
   order all eight pairs correctly? Then try an NLI model without the question in the premise and explain
   the difference (§12.4).
4. **Judge biases.** With `judge_bias.py`'s data, estimate how often the judge would agree with people if
   it were replaced by "always choose the longer answer". What does that baseline tell you about the
   judge's measured agreement (§12.5)?
5. **The cost of RAGAS.** Count the model calls and tokens that `ragas_local.py` makes per item for each
   metric, and estimate the cost of scoring 2,000 items with a hosted judge at a price you look up. Which
   metric would you drop first to halve the cost, and what would you lose (§12.6)?
6. **A slice rule.** For the gate of §12.9, plot the probability that the slice rule (a fall of 20 points
   or more with at least three items broken) blocks an unchanged system, as a function of slice size from
   5 to 200 items, given the run-to-run noise you measured with `eval_noise.py`. Choose rule parameters
   that keep false blocks below 1% per release (§12.9).
7. **Promotion as code.** Extend `tracking.py` so that moving the `production` alias also writes the
   evaluation run's ID and the gate's report as tags on the prompt version. Then write the query that
   answers "which run justified the version serving today?" (§12.10).
8. **A broken workflow.** Write three more mistakes for `lint_mistakes.sh`: a job that uses a secret
   without naming its environment, a step whose `if:` refers to a step ID that does not exist, and an
   action pinned to a tag. Predict which checker catches each, then run it (§12.11).
9. **Grace periods.** A service's p99 stream lasts 75 seconds, the load balancer needs 15 seconds to stop
   routing to a terminating pod, and uvicorn drains for at most 60 seconds. Choose the `preStop` delay,
   the application's drain timeout and `terminationGracePeriodSeconds`, and explain what happens to the 1%
   of streams that are longer (§12.12, §12.13).
10. **KV cache arithmetic.** For a model with 32 layers, 8 key-value heads of dimension 128 and BF16
    values, how many bytes does one token's cache take? On an 80 GB GPU holding 16 GB of weights, at 90%
    memory use, how many concurrent 4,000-token conversations fit? How does the answer change with an
    8-bit KV cache (§12.16)?
11. **A drift alarm worth answering.** In `drift_monitor.py`, the topic shift to SQuAD questions was hard
    to see. Try a different encoder, a different statistic (for example, maximum mean discrepancy) or
    per-cluster novelty, and report which detects a 20% share of SQuAD questions without raising false
    alarms on drift-free windows (§12.17).
12. **Sequential boundaries.** Modify `ab_peeking.py` to use an O'Brien–Fleming-style boundary, z_k = c ·
    √(K/k) at look k of K, and choose c by simulation for a 5% overall error rate. Compare its power and
    average sample size with the constant boundary at +2 and +3 points (§12.17).

---

## 12.23 References and Further Reading

**Evaluation sets, contamination and statistics**
- Brown et al., *Language Models are Few-Shot Learners* (2020), for the 13-gram contamination rule:
  https://arxiv.org/abs/2005.14165
- Shi et al., *Detecting Pretraining Data from Large Language Models* (ICLR 2024), Min-K% Prob:
  https://arxiv.org/abs/2310.16789
- McNemar, *Note on the Sampling Error of the Difference between Correlated Proportions or Percentages*
  (Psychometrika, 1947): https://doi.org/10.1007/BF02295996
- Holm, *A Simple Sequentially Rejective Multiple Test Procedure* (Scandinavian Journal of Statistics,
  1979): https://www.jstor.org/stable/4615733

**LLM judges and evaluation frameworks**
- Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* (NeurIPS 2023):
  https://arxiv.org/abs/2306.05685
- Wang et al., *Large Language Models are not Fair Evaluators* (2023): https://arxiv.org/abs/2305.17926
- Panickssery, Bowman and Feng, *LLM Evaluators Recognize and Favor Their Own Generations* (2024):
  https://arxiv.org/abs/2404.13076
- Liu et al., *G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment* (EMNLP 2023):
  https://arxiv.org/abs/2303.16634
- Es et al., *Ragas: Automated Evaluation of Retrieval Augmented Generation* (2023):
  https://arxiv.org/abs/2309.15217
- Saad-Falcon et al., *ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems*
  (NAACL 2024): https://arxiv.org/abs/2311.09476
- RAGAS documentation: https://docs.ragas.io/en/stable/
- DeepEval documentation: https://deepeval.com/docs/getting-started

**Hallucination detection**
- Niu et al., *RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language
  Models* (ACL 2024): https://arxiv.org/abs/2401.00396
- Laban et al., *SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization* (TACL
  2022): https://arxiv.org/abs/2111.09525
- Tang, Laban and Durrett, *MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents* (EMNLP
  2024): https://arxiv.org/abs/2404.10774
- Ravi et al., *Lynx: An Open Source Hallucination Evaluation Model* (2024):
  https://arxiv.org/abs/2407.08488
- Vectara, *Hallucination Evaluation Model (HHEM)*:
  https://huggingface.co/vectara/hallucination_evaluation_model
- Manakul, Liusie and Gales, *SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative
  Large Language Models* (EMNLP 2023): https://arxiv.org/abs/2303.08896
- Farquhar et al., *Detecting hallucinations in large language models using semantic entropy* (Nature,
  2024): https://www.nature.com/articles/s41586-024-07421-0
- Min et al., *FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text
  Generation* (EMNLP 2023): https://arxiv.org/abs/2305.14251
- Gekhman et al., *Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?* (EMNLP 2024):
  https://arxiv.org/abs/2405.05904

**Versioning, CI/CD and containers**
- MLflow documentation, *Prompt Registry*: https://mlflow.org/docs/latest/genai/prompt-registry/
- GitHub Docs, *Security hardening for GitHub Actions*:
  https://docs.github.com/en/actions/security-for-github-actions/security-guides/security-hardening-for-github-actions
- GitHub Docs, *Workflow dependency lockfiles*:
  https://docs.github.com/en/actions/concepts/security/workflow-dependency-lockfiles
- GitHub Docs, *Events that trigger workflows* (forks, `pull_request_target`, `merge_group`):
  https://docs.github.com/en/actions/writing-workflows/choosing-when-your-workflow-runs/events-that-trigger-workflows
- GitHub Docs, *Using conditions to control job execution*:
  https://docs.github.com/en/actions/writing-workflows/choosing-when-your-workflow-runs/using-conditions-to-control-job-execution
- GitHub Docs, *Troubleshooting required status checks*:
  https://docs.github.com/en/pull-requests/how-tos/merge-and-close-pull-requests/troubleshooting-required-status-checks
- GitHub Docs, *Managing environments for deployment*:
  https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments
- actionlint: https://github.com/rhysd/actionlint
- check-jsonschema: https://github.com/python-jsonschema/check-jsonschema
- uv documentation, *Using uv in Docker*: https://docs.astral.sh/uv/guides/integration/docker/
- uv documentation, *Using uv with PyTorch*: https://docs.astral.sh/uv/guides/integration/pytorch/
- FastAPI documentation, *FastAPI in Containers - Docker*: https://fastapi.tiangolo.com/deployment/docker/

**Kubernetes and model serving**
- Kubernetes documentation, *Pod Lifecycle* (termination):
  https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/
- Kubernetes documentation, *Liveness, Readiness, and Startup Probes*:
  https://kubernetes.io/docs/concepts/configuration/liveness-readiness-startup-probes/
- Kubernetes documentation, *Horizontal Pod Autoscaling*:
  https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/
- KEP-3960, *Pod lifecycle sleep action*: https://www.kubernetes.dev/resources/keps/3960/
- Kubernetes blog, *Kubernetes v1.34: DRA has graduated to GA* (2025):
  https://kubernetes.io/blog/2025/09/01/kubernetes-v1-34-dra-updates/
- NVIDIA, *GPU Feature Discovery*:
  https://github.com/NVIDIA/k8s-device-plugin/blob/main/docs/gpu-feature-discovery/README.md
- Kubernetes JSON schemas (as used by kubeconform): https://github.com/yannh/kubernetes-json-schema
- vLLM documentation, *Using Kubernetes*: https://docs.vllm.ai/en/latest/deployment/k8s.html
- vLLM documentation, *Metrics*: https://docs.vllm.ai/en/latest/design/metrics.html
- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (SOSP
  2023): https://arxiv.org/abs/2309.06180

**Cloud platforms**
- Claude documentation, *Claude in Amazon Bedrock*:
  https://platform.claude.com/docs/en/build-with-claude/claude-in-amazon-bedrock
- Claude documentation, *Claude on Amazon Bedrock (InvokeModel and Converse)*:
  https://platform.claude.com/docs/en/build-with-claude/claude-on-amazon-bedrock-legacy
- Claude documentation, *Claude in Microsoft Foundry*:
  https://platform.claude.com/docs/en/build-with-claude/claude-in-microsoft-foundry
- AWS documentation, *AWS App Runner availability change*:
  https://docs.aws.amazon.com/apprunner/latest/dg/apprunner-availability-change.html
- AWS documentation, *OpenAI-compatible API on SageMaker AI real-time endpoints*:
  https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints-openai-compatible.html
- Microsoft Learn, *Azure OpenAI API version lifecycle* (the v1 API):
  https://learn.microsoft.com/azure/foundry/openai/api-version-lifecycle
- Microsoft Learn, *Using serverless GPUs in Azure Container Apps*:
  https://learn.microsoft.com/en-us/azure/container-apps/gpu-serverless-overview

**Hardware and performance**
- Williams, Waterman and Patterson, *Roofline: An Insightful Visual Performance Model for Multicore
  Architectures* (Communications of the ACM, 2009): https://doi.org/10.1145/1498765.1498785
- NVIDIA product pages: H100 https://www.nvidia.com/en-us/data-center/h100/, H200
  https://www.nvidia.com/en-us/data-center/h200/, L4 https://www.nvidia.com/en-us/data-center/l4/

**Online evaluation and experimentation**
- Lopez-Paz and Oquab, *Revisiting Classifier Two-Sample Tests* (ICLR 2017):
  https://arxiv.org/abs/1610.06545
- Rabanser, Günnemann and Lipton, *Failing Loudly: An Empirical Study of Methods for Detecting Dataset
  Shift* (NeurIPS 2019): https://arxiv.org/abs/1810.11953
- Pocock, *Group sequential methods in the design and analysis of clinical trials* (Biometrika, 1977):
  https://doi.org/10.1093/biomet/64.2.191
- O'Brien and Fleming, *A Multiple Testing Procedure for Clinical Trials* (Biometrics, 1979):
  https://doi.org/10.2307/2530245
- Johari et al., *Always Valid Inference: Bringing Sequential Analysis to A/B Testing* (2015; Operations
  Research, 2022): https://arxiv.org/abs/1512.04922
