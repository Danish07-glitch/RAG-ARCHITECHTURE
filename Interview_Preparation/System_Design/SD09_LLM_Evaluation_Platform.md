# SD09 — LLM Evaluation Platform

> **Difficulty:** Hard · **Time:** 60 minutes · **Chapters:** 4, 6, 9, 12 · **Roadmap:** week 24, again in
> week 26
>
> A worked answer that follows the [framework](../08_AI_System_Design_Framework.md). Estimates are
> arithmetic on the stated assumptions; prices are those checked for §11.17 on 7 December 2026. The
> statistics quoted are from Chapter 12's simulations.

## The Prompt

"Forty teams ship features built on language models. Each evaluates differently, if at all, and two recent
releases made answers worse without anyone noticing for a week. Design a shared evaluation platform."

---

## 1. Clarify

| Question | Assumption for this answer |
|---|---|
| What is evaluated? | Prompts, models, retrieval and agent changes: any change that can alter outputs |
| When? | On every pull request that touches them, nightly, before each release, and continuously in production |
| Volume? | 20 evaluation runs a day per team, about 1,000 items each; 20 million production requests a day across teams |
| Who uses it? | Engineers (runs and gates), domain experts (labels), product owners (dashboards) |
| Must it block releases? | Yes: release gates in CI, with an override that is recorded |
| Data sensitivity? | Some datasets contain customer data; access follows the source's permissions |
| Build or adopt? | Open to adopting tools (§12.6, §12.7); the gate logic and data model must be ours |

## 2. Requirements

**Functional.** Versioned datasets with slices and splits; a runner that executes the system under test
with a recorded configuration; scorers of three kinds (code checks, model judges, people); paired
comparisons with confidence intervals and slice breakdowns; release gates callable from CI; online
evaluation of sampled production traces; a labeling queue; judge validation; dashboards over time.

**Non-functional.** Results reproducible from their recorded versions; a pull-request check finishes in
about five minutes; held-out data protected from leaking into prompts; evaluation cost tracked per team;
customer data in datasets handled like production data.

## 3. Estimates

- **Offline volume.** 40 teams × 20 runs × 1,000 items = 800,000 items a day. With two judged criteria per
  item, 1.6 million judge calls a day.
- **Judge cost.** At 2,000 input and 100 output tokens per judgment, a Sonnet 5.5 judge costs \$0.005 a
  call, \$8,000 a day and \$240,000 a month; a Haiku 5.5 judge \$0.00025, \$400 a day and \$12,000 a
  month. Caching verdicts, cheap judges first and judged metrics only on changes that need them are design
  requirements, not optimizations (§12.5).
- **Online.** Judging 1% of 20 million requests on two criteria is 400,000 calls a day, about \$100 a day
  with the small judge.
- **Latency of a run.** 1,000 items at 20 concurrent calls, 3 s for the system and 2 s for judges in
  parallel: about 4 minutes. Pull-request checks share provider rate limits with production, so they run
  through the gateway with their own quota (SD06).
- **Storage.** At about 5 KB per item result (input, output, scores, metadata), 4 GB a day, 1.5 TB a year.
- **Statistics.** With the two Chapter 4 prompts, which disagree on 16.6% of items, a paired test on 500
  items found a true 3-point gain in 34% of simulated evaluations, and on 2,000 items in 90% (§12.3).
  Dataset sizes follow from the smallest change a team needs to detect.

## 4. Baseline Architecture

```mermaid
flowchart TD
    CI["CI job or user"] --> RUN["Runners: run the system<br/>under test via the gateway"]
    DS[("Datasets: versioned, sliced,<br/>development / held-out")] --> RUN
    RUN --> SC["Scorers: code checks,<br/>model judges, people"]
    PROD["Production traces<br/>(sampled)"] --> SC
    SC --> RS[("Results store<br/>item × run × version")]
    RS --> CMP["Comparison:<br/>paired statistics, slices"]
    CMP --> GT["Release gate:<br/>pass or block, with reasons"]
    SC --> LQ["Labeling queue"]
    LQ --> DS
```

*Figure SD9.1 — Offline runs and sampled production traces flow through the same scorers into one
results store; gates compare runs, and disagreements and failures become labeled items.*

A pull-request run: the CI job names a dataset version and a candidate configuration (prompt, model,
retrieval index, decoding settings); runners execute every item through the gateway; scorers record per
item results; the comparison pairs them with the latest production run on the same dataset version; the
gate returns pass or block with every reason (§12.9).

## 5. Deep Dives

### The data model is the product

Everything is versioned and every result row points to its versions: dataset (items and labels), system
configuration (prompt hash, model identifier as served, index version, decoding settings), scorer (code
version, judge prompt and model). Without this, a score cannot be reproduced or compared, and "the score
dropped" has no answer. Items carry slices (language, topic, difficulty, customer tier) assigned when they
are added, since a slice that is computed afterwards tends to be the one that explains the result. Each
dataset has a development split that anyone may inspect and a held-out split used only by gates, never
shown in prompts or debugging sessions, and refreshed periodically (§12.3). Access to items follows the
permissions of the data they came from.

### Scorers and judge validation

Code checks first: they are free and exact (valid JSON, required fields, citations that point to provided
sources, refusal phrases). Model judges for what code cannot check, with binary criteria or pairwise
comparison against a rubric, run in both orders for pairwise judgments (§12.5). A judge is a model under
evaluation too: each judge version is validated against human labels on a sample, with agreement between
people as the ceiling, before its scores are trusted, and judge changes start a new score series rather
than continuing the old one. Cache verdicts by judge version, input and output, so unchanged outputs are
never judged twice. People label where judges are uncertain or disagree, through a queue that feeds the
datasets.

### Comparisons and gates that do not cry wolf

Compare paired results on the same items, which is far more sensitive than comparing two accuracies
(§12.3). A gate checks must-pass items, the primary metric against a stated policy (superiority for
improvements, non-inferiority with a margin for refactors), every slice, and guardrails such as cost,
latency and refusal rates (§12.9). Slices need a rule beyond significance: in Chapter 12's replay, a
candidate broke 8 of 9 items in one slice, 0.889 to 0.000, and the corrected p-value was 0.053, so a gate
based on significance alone would have passed it. Measure noise by running the same configuration several
times, and treat differences within that noise as no change. A blocked gate reports every reason and
allows an override that records who decided and why.

### Online evaluation

Sample production traces, stratified so rare but important flows are covered, score them with the same
code checks and judges, and track the scores per release (§12.17). Watch for input drift (new topics,
languages, lengths) as well as score drift, since a stable score on changed traffic may mean the judge has
stopped seeing the problems. For A/B tests, fix the metric and sample size in advance and do not stop at
the first significant look: in Chapter 12's simulation of identical versions, checking after every 200
users per arm and stopping at the first p < 0.05 declared a winner in 32.3% of experiments, against 4.7%
for one test at the planned end (§12.17). Failures found online become dataset items, which is how the
golden set keeps up with real use.

## 6. Evaluation

The platform is evaluated by whether it catches regressions: replay past incidents, such as the two
releases in the prompt, and check that the gate would have blocked them; seed known regressions into
candidates and measure the detection rate; track false blocks, since a gate that blocks good changes gets
overridden until it is ignored. Also measure judge agreement with people per criterion, the time to a
pull-request result, evaluation cost per team, and adoption: the share of releases that passed a gate.

## 7. Operations

| Failure | Mitigation |
|---|---|
| Provider outage during CI | Retries in the gateway; the gate reports "incomplete", not "pass" |
| Judge model deprecated | Pinned judge versions; validate the replacement before switching; new score series |
| Held-out items leak into a prompt | Access controls on the split; contamination checks (§12.3); refresh the split |
| Cost spike from a team's loop | Per-team quotas and budgets through the gateway |
| Flaky scores | Repeat runs to measure noise; noise-aware thresholds |
| Teams override every block | Review overrides monthly; fix the gate's false blocks |

## 8. Trade-offs

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Judging | Cheap judge everywhere, strong judge or a person when uncertain | Strong judge on every item | 20-fold cost; validate both |
| Dataset size | Sized by power for the smallest change that matters | A round number | 500 items missed a 3-point gain two times in three |
| Gate rule | Policy per change type, plus slice rules | One significance test | Small slices never reach significance |
| Platform scope | Shared runners, data model and gates; team-owned datasets and scorers | Central team owns all | Teams know their domains |
| Tools | Adopt libraries for metrics; own the data model and gates | Build everything | Metrics are commodities; gates encode policy |

## 9. Follow-up Questions

- *How do you evaluate an agent that takes many steps?* (Final outcome checks plus trajectory checks on
  tool calls, run in sandboxes with fake tools (§9.14).)
- *How do you evaluate a model upgrade forced by a deprecation?* (Full suite against the current model,
  non-inferiority policy, per-slice review; schedule it before the deadline.)
- *Can you use production feedback as labels?* (Thumbs and edits are biased and sparse; use them to pick
  traces for review, not as ground truth.)
- *How do you stop teams tuning to the gate?* (Held-out split used only by gates, refreshed; development
  split for everything else.)
- *What about safety evaluations?* (Shared must-pass sets for refusals and injection, maintained centrally
  and run by every gate.)

## 10. What a Strong Answer Includes

- A versioned data model linking every score to dataset, system and scorer versions.
- Paired comparisons, datasets sized by power, slice rules and measured noise.
- Judges validated against people, with costs controlled by caching and cascades.
- Online sampling that feeds new items back into the datasets.
- The platform judged by the regressions it catches and the good changes it does not block.

**Go deeper:** §4.10, §6.14, §9.14, §12.3, §12.5, §12.9, §12.10, §12.17 · [File
06](../06_Agents_Fine_Tuning_and_Evaluation.md), Q88–Q95.
