# Interview Preparation

> **Part V of the course** · 204 questions and problems in seven files (120 GenAI questions, Q1–Q120, and
> 84 coding, backend and machine learning items), a system design framework, and ten worked system design
> exercises · Used every week of the [roadmap](../00_Course_Roadmap.md), with a sprint in week 26 ·
> Difficulty marked *(Easy)*, *(Medium)* or *(Hard)*
>
> The questions are representative of those asked in GenAI engineering interviews, written for this
> course. None is attributed to a company, and interview formats differ between employers and change
> over time, so read the descriptions of interview rounds below as editorial judgment, not as a promise
> about any particular loop. Numbers in the answers come from the course's own runs, with the section
> that produced them.

> **In plain words.** Interviews test whether you can explain how things work, build them, and decide
> between alternatives with evidence. This folder gives you questions with short model answers, coding
> problems with tested solutions, and worked system designs. Use them to practise out loud, score
> yourself honestly, and go back to the chapter whenever an answer surprises you.

---

## How to Study This Part

**The big picture.** Every chapter ends with its own interview questions, which test that chapter. The
files here mix chapters the way a real interview does, add coding and system design, and are drilled aloud
and timed. The work is spread over the 26 weeks: a few questions every week, a design exercise every few
weeks, and a sprint at the end. Cramming everything in week 26 does not work, because explaining something
well takes several attempts spaced apart.

| Part | Files | The question it answers |
|---|---|---|
| Coding and foundations | 01, 02, 03 | Can you write correct code, query data, and explain the machine learning underneath? |
| GenAI knowledge | 04, 05, 06 | Do you know how LLMs, prompting, retrieval, agents, fine-tuning and evaluation work, and when each fails? |
| Production | 07 | Can you run an LLM service, debug it, and control its cost and latency? |
| System design | 08 and System_Design/ | Can you design an AI system from a vague prompt, with estimates, evaluation and operations? |
| Your own work | §13.5 | Can you defend what you built, decision by decision, with evidence? |

**Jargon buster.**

| Term | Plain meaning |
|---|---|
| Loop | The full set of interviews for one role, often on one day or over a week |
| Screen | A short first interview, by a recruiter or an engineer, before the loop |
| Coding round | Writing working code for a problem while explaining your thinking |
| System design round | Designing a system from a short prompt on a whiteboard, in 45 to 60 minutes |
| Deep dive | A conversation about a project you built, following each decision down |
| Behavioral question | "Tell me about a time when…": how you worked, decided and recovered |
| Take-home | A small project done at home, then discussed |
| Follow-up | The next question on the same thread, usually "why?" or "how do you know?" |
| Leveling | Deciding which seniority an offer is for, from how you answered |
| STAR | Situation, Task, Action, Result: a structure for behavioral answers |
| Dossier | Your one-page summary of a project: numbers, decisions, failures, limits (§13.5) |

---

## What Is in This Folder

| File | Contents | Items | Easy / Medium / Hard | Chapters | Roadmap weeks |
|---|---|---|---|---|---|
| [01](01_Python_Coding_and_Data_Structures.md) | Python coding and data structures | C1–C18, PY1–PY10 (28) | 8 / 16 / 4 | 1–3, 6, 9–12 | 1–2, then throughout |
| [02](02_Backend_Distributed_Systems_and_SQL.md) | Backend, distributed systems and SQL | B1–B8, D1–D10, S1–S12 (30) | 6 / 20 / 4 | 7, 9, 11 | 12, 22–23 |
| [03](03_Machine_Learning_and_Deep_Learning.md) | Machine learning and deep learning | M1–M20, MC1–MC6 (26) | 6 / 18 / 2 | 1–3 | 1–6 |
| [04](04_LLM_Architecture_and_Inference.md) | LLM architecture and inference | Q1–Q30 (30) | 8 / 20 / 2 | 2, 3 | 3–6 |
| [05](05_Prompting_Embeddings_and_RAG.md) | Prompting, embeddings and RAG | Q31–Q65 (35) | 5 / 27 / 3 | 4–6 | 7–10 |
| [06](06_Agents_Fine_Tuning_and_Evaluation.md) | Fine-tuning, agents and evaluation | Q66–Q95 (30) | 4 / 19 / 7 | 8, 9, 12 | 14–15, 17–18, 24 |
| [07](07_Production_Troubleshooting_Cost_and_Latency.md) | Production, troubleshooting, cost and latency | Q96–Q120 (25) | 5 / 16 / 4 | 11 | 22–23 |
| [08](08_AI_System_Design_Framework.md) | The AI system design framework | A method and ten exercises | — | 6, 9, 11, 12 | 11, 13, 19, 21–26 |

Every question in files 01–07 has the same parts: the question and its difficulty, a short model answer, a
follow-up with its answer, and **Go deeper**, the sections and chapter questions where the full
explanation lives. Each of these files ends with a **Self-Check** table that maps groups of questions to
the sections to study when you struggle with them. Every coding solution and SQL query in files 01–03 was
run, and the output under it is the output of that run; each file also says how its solutions were checked
independently (a test suite, a reference library, or a recomputation in plain Python).

The system design exercises are complete worked answers, each following the framework of file 08:

| Exercise | Design | Difficulty | Week |
|---|---|---|---|
| [SD01](System_Design/SD01_Enterprise_RAG_Platform.md) | Enterprise RAG platform with permissions and citations | Medium | 11 |
| [SD02](System_Design/SD02_AI_Powered_Search_Engine.md) | AI-powered search engine | Hard | 13 |
| [SD03](System_Design/SD03_Multi_Agent_Workflow_Platform.md) | Multi-agent workflow platform | Hard | 19 |
| [SD04](System_Design/SD04_ChatGPT_Like_Application.md) | ChatGPT-like application | Hard | 22 |
| [SD05](System_Design/SD05_Multi_Tenant_AI_Assistant.md) | Multi-tenant AI assistant: a support copilot | Hard | 23 |
| [SD06](System_Design/SD06_AI_API_Gateway.md) | AI API gateway | Medium | 23 |
| [SD07](System_Design/SD07_Document_Processing_System.md) | Scalable document processing system | Medium | 21 |
| [SD08](System_Design/SD08_Realtime_Conversational_AI.md) | Real-time conversational AI: a voice support line | Hard | 21 |
| [SD09](System_Design/SD09_LLM_Evaluation_Platform.md) | LLM evaluation platform | Hard | 24 |
| [SD10](System_Design/SD10_Cost_Efficient_Inference_Service.md) | Cost-efficient multi-model inference service | Hard | 25 |

Each chapter's own questions are in its Interview Questions section: §1.13, §2.16, §3.16, §4.13, §5.16,
§6.26, §7.18, §8.19, §9.20, §10.15, §11.21 and §12.21. The project deep dive is prepared in §13.5.

---

## How GenAI Engineering Interviews Are Structured

Loops combine some of the rounds below; the number, the order and the names vary.

| Round | What it tests | Prepare with |
|---|---|---|
| Screen | Motivation, fit, and a clear two-minute account of a project | §13.4, the two walkthroughs of §13.5 |
| Coding | Correct, readable code with tests and complexity; sometimes practical tasks such as chunking text, limiting rates or batching calls | File 01; SQL in file 02 |
| ML and GenAI fundamentals | The mechanisms under the models: tokens, attention, decoding, embeddings, retrieval, fine-tuning, evaluation | Files 03–06 and the chapter questions |
| AI system design | Requirements, estimates, architecture, deep dives, evaluation, operations | File 08 and SD01–SD10; B and D questions in file 02 |
| Production and troubleshooting | An order of investigation, reliability, security, cost and latency | File 07 |
| Project deep dive | Ownership, depth, judgment, evidence and honesty about limits | §13.5 and your dossier |
| Behavioral | How you work with people, decide under pressure and recover from mistakes | STAR stories (§13.5) |
| Take-home | A small working system with an evaluation and a clear README | Projects P1–P8 |

## What Interviewers Expect at Each Level

| Level | Expectation |
|---|---|
| Entry | Correct fundamentals; working, tested code; can say what a library call does underneath; honest about what they have not done |
| Mid-level | Owns a feature end to end; chooses between alternatives with reasons; measures quality with an evaluation set; knows timeouts, retries, caching and cost |
| Senior | Turns a vague problem into requirements and estimates; anticipates failures; designs evaluation and rollout; weighs cost, risk and team constraints; explains clearly to non-specialists |

For system design rounds, file 08 shows what weak and strong answers look like, area by area.

---

## Answer Shapes

Most good answers have a recognizable shape. Practise the shapes until they are automatic, so your
attention goes to the content.

- **A concept question, in 60 to 90 seconds.** The answer in one sentence; the mechanism; a trade-off or a
  failure mode; one number with its conditions; then stop and let the interviewer choose the next thread.
  File 04, Q11 is a model: the formula first, then the numbers that follow from it.
- **A troubleshooting question.** What you would look at first and why; what each observation would rule
  in or out; the fix; what prevents it next time (a test, an alert, a gate).
- **A coding problem.** Restate the problem and ask about inputs; work two examples, one an edge case;
  give a simple correct solution, then improve it; test it aloud; state its complexity.
- **A system design.** The seven steps of file 08: clarify, estimate, a baseline, deep dives, evaluate,
  operate, then evolve and summarize.
- **A project deep dive.** Your dossier and a follow-up ladder for each key decision (§13.5, Figure 13.4).
- **A behavioral question.** Situation, Task, Action, Result, ending with a measured result and what you
  learned (§13.5).

## Scoring Yourself

Score each answer you practise, out loud and timed, on five criteria, 0 to 2 points each:

| Criterion | 0 | 1 | 2 |
|---|---|---|---|
| Correctness | Wrong or vague | Right, with gaps | Right and precise |
| Mechanism | Names only ("it uses attention") | Describes the steps | Explains why it works and when it fails |
| Evidence | None | A general claim | A number with its conditions, or a formula worked through |
| Trade-offs | One option | Alternatives named | When to choose each, and what each costs |
| Delivery | Rambling, or over three minutes | Structured but long | Answer first, within 90 seconds |

Aim for 7 of 10 on Medium questions before moving on, and keep a **miss list** of every question that
scored 5 or less. Re-answer the miss list after three days and again after a week, before reading the
model answer: retrieval spaced over days is what makes an explanation stick.

---

## Using It Week by Week

The roadmap's **Interview** row names the questions for each week. A routine that fits in about two hours
a week:

1. **After each chapter:** its own interview questions, closed-book, checked against the model answers.
2. **Each week:** the roadmap's questions from this folder, aloud and timed, scored with the rubric.
3. **Coding:** one or two problems from file 01 each week from week 1, in 25 to 35 minutes each.
4. **System design:** the exercise the roadmap names, attempted on paper for 45 minutes before reading
   the worked answer, then compared with its section "What a Strong Answer Includes".
5. **The miss list:** ten minutes each week.

**Week 26, the sprint.** Re-answer the whole miss list; run every system design exercise again in 45
minutes each, with a peer playing the interviewer if you can; rehearse the dossier and both walkthroughs
of your capstone; run three mock deep dives (§13.5); prepare three STAR stories.

**Practising with a model as the interviewer.** A language model can ask questions and follow-ups and play
a system design interviewer convincingly. It can also accept a wrong answer or invent a fact, so check its
feedback against the course, and treat it as a practice partner rather than a judge.

## Tracking Your Progress

Copy this table into your notes and fill it in as you go.

| File | First pass (date, average score) | Second pass | Miss list cleared |
|---|---|---|---|
| 01 | | | |
| 02 | | | |
| 03 | | | |
| 04 | | | |
| 05 | | | |
| 06 | | | |
| 07 | | | |
| SD01–SD10 | | | |

> **Key takeaways**
> - Drill aloud and timed, a few questions every week, and score yourself with the rubric.
> - Answer first, then the mechanism, a trade-off and one number with its conditions.
> - Keep a miss list and re-answer it after three days and a week.
> - Attempt each system design on paper before reading the worked answer.
> - Your own project, defended with your own numbers, is the strongest material you have (§13.5).
