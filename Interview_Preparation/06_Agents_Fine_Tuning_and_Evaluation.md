# Interview Preparation 06 — Fine-Tuning, Agents and Evaluation

> **Questions Q66–Q95** · Chapters 8, 9 and 12 · Roadmap weeks 14–15, 17–18 and 24 · Difficulty: *(Easy)*,
> *(Medium)*, *(Hard)*
>
> These are representative questions of the kind asked in GenAI engineering interviews. None is
> attributed to a company. The numbers in the answers come from the course's own runs (Qwen2.5-0.5B or
> SmolLM2-135M on a laptop CPU, TREC question classification, the 24-task shop environment of Chapter
> 9), with the section that produced them. Quote them as evidence of a method and its conditions, not as
> general facts about all models.

**How to use this file.** Answer each question aloud in 60 to 90 seconds before reading the model answer.
Then answer the follow-up. Fine-tuning and agent questions reward a story with a measurement in it ("on
TREC, 60 examples took a 0.5B model from 56% to 85%…"); evaluation questions reward a clear rule followed
by the reason for it. **Go deeper** points to the section and chapter question with the full explanation.

---

## Fine-Tuning Foundations (Q66–Q71)

**Q66. A stakeholder says "we should fine-tune the model." What do you ask before agreeing?** *(Easy)*

Which gap fine-tuning is meant to close. Fine-tuning changes behavior: a format, a style, a narrow skill,
a shorter prompt. It is a poor way to add facts that change, need citing or need per-user access control;
that is retrieval's job. Then: what does the best prompt score on a held-out evaluation set, how much
labeled data exists, and what volume, latency and cost the feature must meet. On TREC question
classification the best prompt reached 65.6% with 337 tokens, and a LoRA adapter trained on 60 examples
reached 85.2% with a 35-token instruction after 3.8 minutes on a laptop CPU. That result justified
fine-tuning; a prompt that already met the bar would not have.

- *Follow-up:* The team wants the model to "know" the company wiki. What do you recommend? (RAG over the
  wiki, with citations and access control; fine-tune only if a behavior, such as answer format, still
  falls short.)
- **Go deeper:** §8.1, §8.15 · [Chapter 8](../08_Fine_Tuning_and_Customization.md), Q1.

**Q67. Explain what LoRA trains, with numbers for a real model.** *(Medium)*

LoRA freezes each chosen weight matrix $W$ and learns a low-rank update, so the layer computes
$Wx + \frac{\alpha}{r} BAx$ with $A$ of shape $r \times d_{in}$ and $B$ of shape $d_{out} \times r$. $B$
starts at zero, so training begins exactly at the base model, and $\alpha/r$ scales the update so that
changing the rank does not change the effective learning rate. With rank 16 on every linear layer of
Qwen2.5-0.5B, LoRA trains 8.8 million of 494 million parameters. AdamW's state shrinks from 3,769 MB to 67
MB, peak memory from 8.4 GB to 4.5 GB, and a training step from 15.8 s to 7.2 s on the course CPU.

- *Follow-up:* Why is the update low-rank at all? (Fine-tuning updates have been found to have low
  intrinsic rank; a rank-16 update is enough for a narrow behavior, and rank matters less than which
  layers are adapted.)
- **Go deeper:** §8.5, §8.6 · [Chapter 8](../08_Fine_Tuning_and_Customization.md), Q2.

**Q68. Estimate the memory to fully fine-tune a 7B model, then with LoRA and QLoRA.** *(Medium)*

Count bytes per parameter. Mixed-precision AdamW keeps 16-bit weights (2 bytes) and gradients (2), two
32-bit moments (8) and a 32-bit master copy (4): 16 bytes, or about 112 GB (104.3 GiB) for 7 billion
parameters, before activations. LoRA keeps the frozen base in 16 bits, 2 bytes per parameter, about 13
GiB, plus a small adapter with its own optimizer state. QLoRA stores the base in NF4 with double
quantization, about 0.52 bytes per parameter, about 3.4 GiB. The arithmetic says why a 7B full fine-tune
needs several data-center GPUs while QLoRA fits on one consumer card.

- *Follow-up:* What is missing from that count? (Activations, which grow with batch size and sequence
  length; gradient checkpointing trades compute to shrink them.)
- **Go deeper:** §8.4, §8.7 · [Chapter 8](../08_Fine_Tuning_and_Customization.md), Q3 and Q4.

**Q69. What does QLoRA change, and does it cost quality?** *(Medium)*

QLoRA freezes the base model in 4-bit NormalFloat (NF4) and trains a 16-bit LoRA adapter on top. NF4's 16
levels are quantiles of a normal distribution, which suits weights that are roughly normal; double
quantization stores the scales in 8 bits, bringing storage to about 4.127 bits per weight. In the course,
NF4 raised WikiText-2 perplexity from 17.59 to 19.47 while int4 at the same block size raised it to 22.12.
An adapter trained on the NF4-rounded base (simulated on a CPU) scored 0.954 on TREC against 0.948 on the
full-precision base, a difference McNemar's test could not distinguish from zero (p = 0.58).

- *Follow-up:* Why does NF4 beat int4 with the same number of bits? (Its levels sit where the weights are:
  mean relative error 0.095 against 0.118, because int4's evenly spaced grid wastes levels in the sparse
  tails.)
- **Go deeper:** §8.7 · [Chapter 8](../08_Fine_Tuning_and_Customization.md), Q3.

**Q70. What is loss masking in chat fine-tuning, and what breaks if you get the template wrong?** *(Easy)*

The training example is the whole rendered conversation, but the loss is computed only on the assistant's
tokens, including the end-of-turn token, so the model learns to answer and then stop. In the TREC runs
only 900 of 17,113 tokens, 5.3%, were trained. Training on every token scored 0.938 against 0.948 for the
mask (p = 0.36), so on this task the difference was small, but the mask keeps capacity for the answer and
stops the model from learning to write the user's turns. The template matters more: train and serve with
the same chat template and system prompt, or the adapter meets inputs it never saw.

- *Follow-up:* What happens if the end-of-turn token falls outside the mask? (The model never learns to
  stop and runs on until `max_tokens`.)
- **Go deeper:** §8.3 · [Chapter 8](../08_Fine_Tuning_and_Customization.md), Q14.

**Q71. Which checks run on a fine-tuning dataset before the first training run?** *(Medium)*

Duplicates and conflicts, overlap with the test set, class or task balance against the test set, token
lengths against the context budget, and the template rendered on real examples. On TREC's 5,452 training
questions the checks found 5,378 distinct ones and no conflicting labels, but 11 test questions appeared
verbatim in training and one more as a near-duplicate ("23rd" against "3rd" president), which would
inflate the test score. Class shares also differed: descriptions were 21.3% of training and 27.6% of test.
The longest example was 99 tokens, 40 of them template. Each check costs seconds; finding the same problem
after a two-hour run costs the run.

- *Follow-up:* You add a new special token. What do you check? (That its embedding row gets trained: it
  was never read in pretraining, its norm was 0.296 against a median of 0.451, and with tied embeddings
  the same row decides how readily the model writes it. Train it with `modules_to_save` or PEFT's
  `trainable_token_indices`, or use existing tokens.)
- **Go deeper:** §8.8 · [Chapter 8](../08_Fine_Tuning_and_Customization.md), Q6.

---

## Training, Evaluating and Serving Fine-Tunes (Q72–Q77)

**Q72. How many training examples do you need?** *(Medium)*

Measure it with a learning curve rather than guessing. On TREC with LoRA, 60 examples gave 0.852, 300 gave
0.948 and 1,500 gave 0.974, with training times of 3.8, 22.8 and 100.6 minutes on a laptop CPU. The curve
flattens: the first 300 examples bought 39 points and the next 1,200 bought 2.6. Start with a pilot of a
few hundred clean examples, evaluate on held-out data, and add data only where the errors show a gap. The
training loss is no guide: it fell to 0.005 on the largest run, which says the model memorized its
training set, not that it generalizes.

- *Follow-up:* You have no labels but access to a stronger model. What then? (Distillation: the teacher
  labels real inputs and a smaller student learns from them. The student is capped by the teacher: in §8.9
  it scored 0.620 against the teacher's 0.656, and 0.914 when trained on gold labels. Check the teacher on
  a gold sample first.)
- **Go deeper:** §8.9, §8.10, §8.16 · [Chapter 8](../08_Fine_Tuning_and_Customization.md), Q6 and Q10.

**Q73. Your adapter scores 97% offline. What else do you check before release?** *(Hard)*

What else it changed and how fragile it is. Sensitivity to the prompt: the 1,500-example adapter scored
0.976 with a reworded instruction but 0.656 with no instruction at all, so it must ship with an
instruction. Forgetting: on 198 MMLU geography questions the base scored 0.566 and the adapter 0.551
(McNemar p = 0.65), no measurable loss within what 198 questions can show, plus spot checks of general
replies. Then a paired comparison against the production baseline, per slice, and an evaluation of the
exact artifact that will be served, with its quantization, template and system prompt.

- *Follow-up:* Users say the new model is worse, but offline it wins. Why? (The evaluation set no longer
  matches traffic, the serving template or prompt differs from training, or the regressions hide in a
  slice the average covers.)
- **Go deeper:** §8.12 · [Chapter 8](../08_Fine_Tuning_and_Customization.md), Q5 and Q12.

**Q74. Does quantizing a fine-tuned model break it?** *(Medium)*

It can, and only an evaluation of the quantized model tells you. The merged TREC model scored 0.974
unquantized. Int8 in blocks of 64 changed no answer. NF4 scored 0.982, fixing 4 answers and breaking none.
Int4 at the same 4 bits and block size scored 0.490, breaking 246 of 500 answers. The fine-tune's behavior
lived in small weight differences that int4's coarse, evenly spaced grid erased. The rule is to evaluate
the artifact you ship, with paired tests against the unquantized model, because the 16-bit score says
little about the 4-bit one.

- *Follow-up:* Why might the NF4 model score higher than the unquantized one? (Noise: 4 fixed and 0 broken
  gives p = 0.13; treat it as no difference.)
- **Go deeper:** §8.14 · [Chapter 8](../08_Fine_Tuning_and_Customization.md), Q17.

**Q75. Merge the adapter into the base, or serve it separately?** *(Medium)*

Merging folds $\frac{\alpha}{r}BA$ into $W$, so the served model is an ordinary model: in the course the
merged and unmerged models differed by at most 9.0e-05 in their logits, with forward passes of 977 ms
against 969 ms. Merge when one fine-tune serves all traffic and latency matters. With many fine-tunes on
one base, keep them as adapters and let the server apply them per request (vLLM's `--enable-lora` and
`--lora-modules`), so one copy of the base serves every customer. Adapters can also be combined: summing
the TREC and sentiment adapters (rank 32) kept both tasks, 0.976 on TREC and 0.915 on SST-2.

- *Follow-up:* What limits multi-LoRA serving? (The maximum rank and number of adapters loaded at once,
  and some extra compute per request for the adapter matmuls.)
- **Go deeper:** §8.13, §8.14 · [Chapter 8](../08_Fine_Tuning_and_Customization.md), Q11 and Q18.

**Q76. Explain DPO, and what went wrong when the course used it.** *(Hard)*

DPO trains directly on preference pairs: for each prompt, a chosen and a rejected reply. Its loss raises
the policy's log-probability ratio, against a frozen reference model, for the chosen reply relative to the
rejected one, scaled by $\beta$. There is no reward model and no PPO loop, which makes it simple and
stable. In §8.11, pairs where the brief reply was chosen cut SmolLM2-135M's answers from 64.9 to 10.0
words, with preference accuracy near 1.0 after the first quarter of training. But content went with the
length ("I make dumplings with a lot of flour and water."). DPO learns whatever separates chosen from
rejected; if the pairs differ only in length, length is all it learns.

- *Follow-up:* How would you fix the pairs? (Make chosen replies brief *and* correct, draw them from the
  policy's own samples so they are on-policy, and evaluate content as well as length.)
- **Go deeper:** §8.11 · [Chapter 8](../08_Fine_Tuning_and_Customization.md), Q8.

**Q77. When does GRPO work, and how do you know a run is wasting compute?** *(Hard)*

GRPO samples a group of replies per prompt, scores each with a reward function, often a program that
checks correctness, and pushes up the replies that beat their group's mean. A group in which every reply
gets the same reward has zero advantage and contributes no gradient. So check before training that the
starting model sometimes succeeds, and watch `frac_reward_zero_std` during training. The course's first
run trained SmolLM2-135M for 150 steps (47 minutes) with 99 to 100% of groups giving no signal, and
accuracy stayed at 0.000. With six worked examples in the prompt, 75% of groups gave no signal before
training. Training from that prompt, the reward alone took test accuracy from 0.158 to 0.906 in 150 steps
(3 hours 10 minutes on a CPU), and the no-signal share fell to 53% before climbing back to 72% as more
groups became all-correct: a run that succeeds also runs out of signal.

- *Follow-up:* Why GRPO rather than PPO? (No value network: the group mean is the baseline, which saves
  memory and suits rewards that a program can verify.)
- **Go deeper:** §8.11 · [Chapter 8](../08_Fine_Tuning_and_Customization.md), Q9.

---

## Agents: The Loop, Tools and Planning (Q78–Q82)

**Q78. Walk through an agent loop and say where the runtime enforces limits.** *(Easy)*

The runtime sends the conversation and tool definitions to the model. The model replies with tool calls or
a final answer. The runtime validates each call against its schema and the session's permissions, executes
it, appends the result and loops. Limits live in the runtime: a budget on model calls, tokens, time and
cost, and stopping rules. A failed tool call returns an error message the model can act on; only runtime
failures stop the loop. On the course's 24 shop tasks a 0.5B agent passed 12. Its failures were missing
tool calls, a wrong tool with side effects (`request_refund` for an email request) and misread results,
and one "passed" reply invented a delivery date.

- *Follow-up:* How do you test the loop without paying for a model? (A scripted fake model that returns
  fixed tool calls: fast, free and deterministic, it tests control flow, budgets and error paths.)
- **Go deeper:** §9.2, §9.4 · [Chapter 9](../09_AI_Agents_and_Agentic_Systems.md), Q2.

**Q79. What makes a tool easy for a model to use correctly?** *(Medium)*

A tool shaped like a task, not an endpoint; a description that says what it does and when to use it;
arguments constrained with enums and required fields; results with only what the model needs; errors that
say what to do next; and identity taken from the session, never from model arguments. Descriptions
mattered most in §9.3: terse ones cut correct tool choice from 0.508 to 0.267. Sixteen extra distractor
tools cut it to 0.375 and nearly tripled the prompt. Retrieving tools by relevance kept the prompt short
but did not restore accuracy with the small model, so measure selection end to end.

- *Follow-up:* Where does MCP fit? (It standardizes how tool servers expose tools, so one integration
  works in any MCP client; treat a third-party MCP server like any dependency that can act for you.)
- **Go deeper:** §9.3 · [Chapter 9](../09_AI_Agents_and_Agentic_Systems.md), Q3 and Q4.

**Q80. ReAct text protocol or native tool calling?** *(Medium)*

Native tool calling. The model was trained on its provider's tool format, and the API returns structured
calls instead of text to parse. On the same 24 tasks, native calls passed 12 and the ReAct protocol passed
none (McNemar p = 0.0015). Twenty-nine ReAct replies followed neither format, and each cost a correction
turn: 2.7 model calls, 2.4 times the output tokens and 27.6 s per task against 11.4 s. ReAct's idea,
reasoning between actions, survives in reasoning models, whose reasoning blocks are passed back as the
provider requires.

- *Follow-up:* What did the failed ReAct replies look like? (Function-call syntax the parser rejected, a
  whole invented trajectory in one reply, an invented tool, and correct answers without the required
  marker.)
- **Go deeper:** §9.5 · [Chapter 9](../09_AI_Agents_and_Agentic_Systems.md), Q5.

**Q81. When is plan-and-execute better than a step-by-step loop?** *(Medium)*

When the steps can be known before any result arrives, the planner is capable and the plan is validated in
code. Then planning is cheaper and faster, and safer: untrusted data read during execution cannot add
actions to a fixed plan. In §9.6, planning used about a third of the tokens and finished in 7.5 s against
11.4 s, but passed 5 tasks against the loop's 12. The 0.5B planner filled in the schema without planning:
18 of 24 plans were empty, and three of the five passes were lucky guesses with no tool results at all.
Constrained output guarantees a valid plan, not a sensible one.

- *Follow-up:* How would you catch lucky passes? (Grade the trajectory as well as the answer: which tools
  were called, with which arguments.)
- **Go deeper:** §9.6 · [Chapter 9](../09_AI_Agents_and_Agentic_Systems.md), Q5.

**Q82. Does asking an agent to check its own work fix its mistakes?** *(Medium)*

Only in proportion to the new information the check brings. In the text-to-SQL experiment, execution
feedback cost nine extra model calls and fixed nothing, because most wrong queries ran without error and
returned wrong rows. Self-review with no new information broke two correct queries and fixed none.
Verifiable checks are what help: tests for code, schema and constraint checks, comparisons with known
totals. Safety came from code: a guard that parses the SQL, allows a single `SELECT` and uses a read-only
connection refused both destructive statements.

- *Follow-up:* Where does reflection work best? (At training time, as reinforcement learning with
  verifiable rewards, and at run time where a program can check the output.)
- **Go deeper:** §9.7 · [Chapter 9](../09_AI_Agents_and_Agentic_Systems.md), Q6.

---

## Agents: Memory, State and People (Q83–Q87)

**Q83. Design memory for an assistant whose conversations run to hundreds of turns.** *(Medium)*

Keep the recent turns verbatim, store older statements or extracted facts in a searchable store, and
retrieve the few that matter for each new message into a short labeled list. In §9.8, retrieval over past
turns recalled 40 of 40 facts with 229 tokens, while the full history recalled 31 of 40 with 1,066. A
sliding window forgot every older fact, and running summaries kept 8 of 33 despite an instruction to keep
them. Being in the context was not enough: facts from the last six exchanges were mostly missed unless
retrieval repeated them in the labeled list.

- *Follow-up:* What about long-term memory across sessions? (The same store with per-user scoping, plus
  rules for what is saved, when it expires and how a user can see and delete it.)
- **Go deeper:** §9.8 · [Chapter 9](../09_AI_Agents_and_Agentic_Systems.md), Q7.

**Q84. The process crashes in the middle of a refund workflow. What happens on restart?** *(Hard)*

With checkpoints the run resumes from the last saved step, which gives at-least-once execution: a step
that ran but crashed before its checkpoint runs again. For a lookup that costs time; for a refund or an
email it repeats the side effect. The course's crash test sent the email twice without idempotency keys
and once with them. So derive an idempotency key from the run and step for every side effect, prefer
naturally idempotent operations and unique constraints, and checkpoint the model's output as well as its
input, because a repeated call may decide differently.

- *Follow-up:* What do durable-execution engines add? (They record each step's result and replay it on
  recovery, handle timers and retries; the idempotency of external side effects is still your job.)
- **Go deeper:** §9.9 · [Chapter 9](../09_AI_Agents_and_Agentic_Systems.md), Q8.

**Q85. How do LangGraph's checkpointers and interrupts work, and what do they not do for you?** *(Medium)*

A checkpointer saves the graph's state after every step under a thread ID; the course's agent wrote ten
checkpoints for two short turns. Reusing the thread ID restores the history, so a follow-up such as "that
order" resolves. `interrupt()` pauses a node and saves the state; the run resumes, even in a new process
built from the SQLite checkpoint, when the caller sends `Command(resume=...)` on the same thread. The
resumed node runs again from its start, so side effects belong after the `interrupt()` call. What it does
not give you is idempotent side effects or customer-facing wording: the small model garbled the rejection
message, which code should write.

- *Follow-up:* Which checkpointer in production? (A database-backed one, such as Postgres; the in-memory
  saver loses everything when the process exits.)
- **Go deeper:** §9.10, §9.11 · [Chapter 9](../09_AI_Agents_and_Agentic_Systems.md), Q9.

**Q86. Which agent actions need human approval, and how do you keep reviews meaningful?** *(Medium)*

Classify actions by reversibility, blast radius, value, and whose data and authority are involved; an
irreversible, large or third-party-affecting action needs approval. Put the rule in code, as a policy
function in front of the tools, never only in the prompt. Show the reviewer the proposed call, its context
and its consequences, and let them approve, edit or reject. Then watch the reviews: track approval rate
and review time per tier. A tier approved 99% of the time in two seconds is either too strict or
rubber-stamped. Keep hard limits inside the tools as well, and time out pending approvals.

- *Follow-up:* What does the agent do while it waits? (Nothing: the run is checkpointed and paused, and
  the customer is told the request is under review.)
- **Go deeper:** §9.13 · [Chapter 9](../09_AI_Agents_and_Agentic_Systems.md), Q9 and Q17.

**Q87. When is a multi-agent design justified?** *(Medium)*

When sub-tasks are independent and each benefits from its own context, such as parallel research over
separate sources. Otherwise a split mostly adds calls and failure points. In §9.12 a supervisor with two
specialists passed 15 of 24 against 12 for the single agent (not significant), mostly because each
specialist saw a shorter tool list, which a single agent could also get. The supervisor sent all 24
requests to the same specialist, and the design doubled model calls (3.7 against 1.8 per task), so latency
roughly doubled. Try fewer or better tools first, and measure routing accuracy on its own.

- *Follow-up:* What does each sub-agent need from the supervisor? (A complete brief: goal, constraints,
  what to return and in what format, because it does not see the supervisor's context.)
- **Go deeper:** §9.12 · [Chapter 9](../09_AI_Agents_and_Agentic_Systems.md), Q14.

---

## Evaluation (Q88–Q95)

**Q88. How do you evaluate an agent rather than its answers?** *(Hard)*

Run each task several times and in several phrasings, and grade the outcome and the trajectory together.
On 24 tasks in four phrasings, pass@4 (solved at least once) was 20 of 24, but pass^4 (solved every time)
was 0 of 24. A customer-facing agent needs pass^k. Phrasing moved results more than any agent change:
reworded requests passed 5 of 24 against 12 for the plain ones. Outcome-only grading overstated success: 9
of 39 right outcomes were reached without the expected tools. Report latency percentiles too; the slowest
run took three times the mean.

- *Follow-up:* What is the trajectory grade? (Whether the right tools were called with the right
  arguments, no forbidden action was taken, and the answer is supported by tool results.)
- **Go deeper:** §9.14 · [Chapter 9](../09_AI_Agents_and_Agentic_Systems.md), Q10 and Q11.

**Q89. Why are exact match and ROUGE poor metrics for open-ended answers?** *(Easy)*

They count shared words, not meaning, so a wrong answer that differs by one token scores high and a
correct paraphrase scores low. In §12.4, for eight pairs of a correct and a wrong answer to the same
question, exact match, token F1 and ROUGE-L never scored the correct answer higher, and embedding cosine
did so once. A one-token error, 1991 for 1989, scored 0.88 token F1. An NLI model's entailment score
ranked all eight correctly. Use exact match only for closed answers, and for open ones an entailment model
or a validated judge, checked against human labels.

- *Follow-up:* Why did cosine fail? (A negation or one changed number barely moves a sentence embedding:
  the wrong answers scored 0.84 to 0.94.)
- **Go deeper:** §12.4 · [Chapter 12](../12_LLMOps_Evaluation_and_Deployment.md), Q1.

**Q90. How large should an evaluation set be?** *(Medium)*

Large enough to detect the smallest difference that matters, which you can compute. With paired scoring
and two prompts that disagree on 16.6% of items, 500 items detect a true 3-point gain only 34% of the
time; 90% power needs about 2,000 items, close to the analytic
$(z_{\alpha/2} + z_\beta)^2 p_d / d^2 \approx 1{,}940$. An unpaired test on the same data found the gain
6% of the time. Small changes are cheaper to judge: at a 5% disagreement rate, 500 items detect 3 points
84% of the time. When the set cannot grow, ask a non-inferiority question instead.

- *Follow-up:* Where do you get the disagreement rate? (From any two earlier runs on the same items.)
- **Go deeper:** §12.3 · [Chapter 12](../12_LLMOps_Evaluation_and_Deployment.md), Q2.

**Q91. Design a release gate for prompt and model changes.** *(Hard)*

Score candidate and baseline on the same items and gate on a paired comparison with an interval: ship if
the candidate is not worse than a chosen margin (non-inferiority), and add per-slice rules. In §12.9 a
candidate scored 0.626 against 0.660 (95% CI −7.0 to +0.2 points), broke 50 answers and fixed 33, McNemar
p = 0.079. A common policy, "block only if significantly worse", would have shipped it. The slices showed
more: abbreviations fell from 8 of 9 to 0, which Holm's correction left unflagged at p = 0.053, and
descriptions lost 13 points. So the gate also blocks a slice that drops 20 points with at least three
items broken.

- *Follow-up:* Why correct for multiple comparisons at all? (With six slices, some will look significant
  by chance; the correction controls that, which is also why small slices need a rule that does not rely
  on significance.)
- **Go deeper:** §12.9, §12.11 · [Chapter 12](../12_LLMOps_Evaluation_and_Deployment.md), Q6.

**Q92. When can you trust an LLM-as-a-judge?** *(Medium)*

When it has been validated against human labels on your task and data, with agreement close to the
agreement between people, and its known biases have been measured: position (swap the order and require
consistent verdicts), length and self-preference. Version the judge model and prompt like code, report
judged scores with intervals, and revalidate on fresh traffic from time to time, because a judge that was
accurate on last quarter's answers can drift with the system it grades.

- *Follow-up:* Pairwise or pointwise? (Pairwise for comparing versions, because relative judgments are
  more consistent; pointwise with a rubric for monitoring one system over time.)
- **Go deeper:** §12.5 · [Chapter 12](../12_LLMOps_Evaluation_and_Deployment.md), Q3.

**Q93. How would you detect hallucinations in a RAG product?** *(Hard)*

Separate unfaithfulness, a claim the retrieved sources do not support, from factual error, a claim that is
false in the world. For faithfulness, run a grounding check over sampled traces, or inline for high-risk
answers: an NLI model, a fine-tuned detector such as HHEM or MiniCheck, or a validated judge. Then act on
the score: show citations, abstain or route to a person. Without sources, consistency across samples
(SelfCheckGPT) flags uncertain answers. Validate any detector on labeled data from your domain, because
detectors' accuracy varies by task.

- *Follow-up:* Inline or offline? (Inline only where the risk justifies the latency; otherwise
  asynchronously on a sample, feeding dashboards and the golden set.)
- **Go deeper:** §12.8 · [Chapter 12](../12_LLMOps_Evaluation_and_Deployment.md), Q5.

**Q94. How do you check whether your test set leaked into training data?** *(Medium)*

Use several checks, because each has blind spots. Long n-gram overlap is the common one, but on TREC only
16 of 500 test questions have 13 or more words, so a 13-gram check is blind to the rest. Normalized exact
matching found 11 test questions in the training set, one with a different label. Near-duplicate search by
3-gram Jaccard found 12 at 0.7 or above. A nearest-neighbour baseline that copies the label of the most
similar training question scored 0.917 on those 12 and 0.723 on the clean 488. Report scores on the clean
subset next to the full set.

- *Follow-up:* What about a hosted model whose training data you cannot see? (Use fresh items written
  after its cutoff, perturbed versions of public items, and private held-out sets.)
- **Go deeper:** §12.3, §8.8 · [Chapter 12](../12_LLMOps_Evaluation_and_Deployment.md), Lab in §12.19.

**Q95. A product manager checks an A/B test every day and wants to stop when it turns significant. What do
you say?** *(Medium)*

That repeated looks inflate false positives. In a simulation with no true difference and a look every 200
users per arm, stopping at the first p < 0.05 declared a winner 32.3% of the time, against 4.7% for one
test at the end. A corrected boundary, |z| > 2.81 for 50 looks, brought it back to 4.2% and still stops
early when the effect is real. With a true 2-point lift it found the winner 72.1% of the time, stopping at
6,280 users per arm on average against 10,000. Either fix the sample size in advance or use a sequential
test designed for peeking.

- *Follow-up:* What else goes wrong in LLM A/B tests? (Novelty effects, metrics that move for reasons
  other than quality, and randomizing by request instead of by user, which leaks between arms.)
- **Go deeper:** §12.17 · [Chapter 12](../12_LLMOps_Evaluation_and_Deployment.md), Q16.

---

## Self-Check

| Topic | You are ready when you can… | Questions |
|---|---|---|
| When to fine-tune | Name the gap fine-tuning closes and the baseline it must beat | Q66, Q72 |
| LoRA and QLoRA | Write the LoRA update and do the memory arithmetic for 7B aloud | Q67–Q69 |
| Data and templates | List the dataset checks and explain the loss mask | Q70, Q71 |
| Release of a fine-tune | Name the four checks beyond the headline score | Q73–Q75 |
| Preference training | Say what DPO and GRPO learn from, and how each run can fail | Q76, Q77 |
| Agent loop and tools | Draw the loop with its limits and describe a good tool | Q78–Q80 |
| Planning and reflection | Say when planning and self-checks help, with a number | Q81, Q82 |
| State and people | Explain at-least-once execution and approval rules in code | Q83–Q87 |
| Agent evaluation | Explain pass^k and trajectory grading | Q88 |
| Metrics and set size | Pick a metric and compute a set size from a disagreement rate | Q89, Q90 |
| Gates and judges | Design a non-inferiority gate with slice rules; validate a judge | Q91, Q92 |
| Integrity | Detect hallucinations and contamination; stop peeking | Q93–Q95 |
