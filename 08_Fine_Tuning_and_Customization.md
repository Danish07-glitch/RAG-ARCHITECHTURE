# Chapter 8 — Fine-Tuning and Model Customization

> **Level 8 of 12** · Estimated time: 2 weeks (18–22 hours, plus a little over ten hours of unattended
> runtime on a laptop CPU) · Prerequisites: Chapter 2 (backpropagation, Adam, transformers), Chapter 3
> (chat templates, memory arithmetic, quantization), Chapter 4 (the TREC prompting experiments and their
> evaluation), Chapter 7 (Hugging Face Transformers and Datasets)
> **What you will build:**
> - a LoRA layer from scratch, checked against finite differences;
> - LoRA fine-tunes of Qwen2.5-0.5B with TRL, compared on the same 500 test questions with the prompts
>   Chapter 4 engineered by hand;
> - an evaluation of the fine-tuned model beyond its own task: prompt changes, general knowledge and
>   behavior on ordinary requests;
> - data-parallel and fully sharded training on two CPU processes;
> - NF4 quantization from scratch and a simulated QLoRA run;
> - merged and quantized versions of the fine-tuned model;
> - a classifier distilled from LLM-labelled data;
> - a DPO run that changes a model's style and a GRPO run that learns from a reward alone.

---

## Chapter at a Glance

Prompting changes what a model is asked. Retrieval changes what it knows at the moment it answers.
**Fine-tuning changes the model itself**: its weights move, so that a behavior you had to ask for in
every prompt, or could not get at all, becomes the default. That is powerful and expensive in ways that
prompting is not. Fine-tuning needs data, compute and an evaluation that catches regressions, and every
model update makes the work go stale.

This chapter treats fine-tuning as an engineering decision rather than a recipe. It starts where
Chapter 4 stopped: Qwen2.5-0.5B classified TREC question types at 56.0% zero-shot, and the best prompt
Chapter 4 could engineer reached 65.6%. Section 8.10 fine-tunes the same model on the same task with LoRA
and measures how much each additional training example buys. The rest of the chapter uses that model to
answer the questions a production team has to answer:

- **Which method?** Full fine-tuning, LoRA, QLoRA or another parameter-efficient method, by memory, speed
  and quality (§8.4–8.7).
- **Which data?** Formats, chat templates and loss masks, deduplication and leak checks, and synthetic
  data from a larger model (§8.3, §8.8, §8.9).
- **Did it work, and what did it break?** Target metrics with confidence intervals, robustness to prompt
  changes, and regression on everything else (§8.12).
- **How is it served?** Merged, combined with other adapters, quantized, or swapped per request
  (§8.13, §8.14).
- **Should it be fine-tuned at all?** The choice between prompting, RAG and fine-tuning, and their
  combinations (§8.1, §8.15).

**The experimental setup.** Everything runs on a laptop CPU without a GPU. The main model is
`Qwen/Qwen2.5-0.5B-Instruct`, the model of Chapters 4, 6 and 7. The preference-optimization experiments
use `HuggingFaceTB/SmolLM2-135M-Instruct`, because they generate text inside the training loop. The same
code, with a larger model and a GPU, is what a production fine-tune looks like: TRL, PEFT and
Transformers do not change between the two. Training on a CPU is slow, but it is reproducible and free,
and every number in this chapter comes from such a run. Beyond the course environment (see the README),
the chapter needs `uv pip install trl peft scikit-learn scipy psutil`.

**Learning objectives.** By the end of this chapter you will be able to:

1. Decide when to fine-tune rather than prompt or retrieve, and justify the decision with an evaluation.
2. Explain supervised fine-tuning, chat templates and loss masking, and prepare a clean, leak-free
   training set.
3. Estimate the memory and time of full fine-tuning, LoRA and QLoRA for a model of any size, and explain
   data parallelism and sharding.
4. Implement LoRA from first principles and configure it in PEFT: rank, alpha, target modules.
5. Fine-tune with TRL and evaluate the result against prompting baselines with paired statistics.
6. Generate synthetic training data and distill a large model into a small one.
7. Explain DPO and GRPO, and run both with TRL.
8. Merge, combine, quantize and serve fine-tuned models, and check that each step preserves quality.

### Priority map

| Topic | Priority | Interview relevance |
|-------|----------|---------------------|
| When to fine-tune: prompting, RAG and fine-tuning compared | **CORE** | High |
| Supervised fine-tuning, chat templates, loss masking | **CORE** | High |
| Full fine-tuning: memory arithmetic, data parallelism, FSDP | **CORE** | High |
| PEFT overview; LoRA in depth | **CORE** | High |
| QLoRA and NF4 | **CORE** | High |
| Dataset preparation and quality | **CORE** | High |
| Synthetic data and distillation | **CORE** | High |
| Training with TRL | **CORE** | Medium |
| Preference optimization: DPO, GRPO | **ADVANCED** | High |
| Evaluating fine-tuned models, regressions and forgetting | **CORE** | High |
| Model merging | **ADVANCED** | Medium |
| Quantizing and serving fine-tuned models | **CORE** | Medium |
| The end-to-end lifecycle: baselines, manifests, staged release | **CORE** | High |

The priorities and interview relevance ratings are editorial judgments. Interviews about fine-tuning
rarely stop at "use LoRA". They ask why fine-tuning was necessary, how the data was built, how you knew
it worked, and what it cost to serve.

---

## How to Study This Chapter

**The big picture.** Fine-tuning changes the model itself, so that a behavior you had to ask for in
every prompt becomes the default. The chapter follows one task from Chapter 4, classifying TREC
questions with Qwen2.5-0.5B, from the prompting baseline (56.0% zero-shot, 65.6% at best) to a LoRA
fine-tune that scores 97.4%. Along the way it asks what each method costs in memory and time, what the
data must look like, how to tell whether a fine-tune worked, what else it changed, and how to serve it.
Retrieval gives a model facts; fine-tuning gives it behavior. Keep that line in mind and most of the
chapter's decisions follow.

| Part | Sections | The question it answers |
|---|---|---|
| Deciding | §8.1–8.2 | When is fine-tuning the right tool, and what can it change or break? |
| How training works | §8.3–8.7 | What does SFT train, what does it cost, and how do LoRA and QLoRA cut the cost? |
| Data | §8.8–8.9 | What makes a good training set, and how can a larger model produce one? |
| Training and preferences | §8.10–8.11 | How do TRL, DPO and GRPO work in practice? |
| After training | §8.12–8.14 | Did it work, what did it break, and how is it merged, quantized and served? |
| The whole picture | §8.15–8.16 | RAG, fine-tuning or both, and the lifecycle of a fine-tune |

**A reading path in three passes.**

| Pass | Read closely | Skim | Goal | Time |
|---|---|---|---|---|
| 1 — The core | §8.1, 8.3, 8.6, 8.10, 8.12 | TRL's dataset formats after the first read | Fine-tune a LoRA adapter and know whether it worked | 7–8 h |
| 2 — Cost and data | §8.4, 8.5, 8.7, 8.8, 8.9 | ZeRO stages, the PEFT method zoo | Estimate memory for any model size; build clean data; distill | 6–7 h |
| 3 — Beyond SFT | §8.2, 8.11, 8.13–8.16 | Serving-engine commands | Use DPO and GRPO, serve fine-tunes, run the lifecycle | 5–7 h |

For interviews, the most asked topics are §8.1 and §8.15 (would you fine-tune, RAG or fine-tuning),
§8.4 (memory arithmetic: 16 bytes per parameter), §8.6 (how LoRA works and why $B$ starts at zero),
§8.7 (QLoRA and NF4) and §8.11 (DPO against RLHF, and when GRPO can learn).

**About the experiments.** Every listing runs on a laptop CPU, and every number comes from such a run.
The cheap ones take seconds to two minutes: `lora_layer.py`, `data_prep.py`, `ddp_demo.py` and
`full_vs_lora.py`. Run them first. Start `sft_lora.py` early, because it takes about two and a quarter
hours and saves the adapters that §8.3 (`loss_mask.py`), §8.12, §8.13, §8.14 and §8.16 load. The long
runs are `merge_adapters.py` (about 1 h 45 min), `distill.py` (about an hour) and `grpo_trec.py` (about
3 h 10 min). The others take 9 to 45 minutes each. In all, the chapter's listings take a little over ten
hours of unattended runtime; read §8.1–8.9 while the first ones run.

**Jargon buster.**

| Term | Plain meaning |
|---|---|
| SFT | Supervised fine-tuning: training on example conversations to write the assistant's replies |
| Chat template | The exact text format that turns a conversation into tokens |
| Loss mask, assistant-only loss | Which tokens are graded during training; usually only the reply |
| Full fine-tuning | Every weight trains |
| PEFT | Parameter-efficient fine-tuning: freeze the model, train a small add-on |
| LoRA, adapter | A low-rank add-on $BA$ beside a frozen matrix / the file that holds it |
| Rank $r$, alpha $\alpha$ | The add-on's size / its scale: the update is multiplied by $\alpha/r$ |
| Target modules | The matrices that get an adapter |
| Optimizer state | AdamW's two running averages per trainable weight: 8 bytes in float32 |
| Activation checkpointing | Keep fewer intermediate results and recompute the rest: compute for memory |
| DDP / FSDP, ZeRO | Copy the whole model to every device / split it across the devices |
| NF4 | A 4-bit format whose 16 levels sit where normally distributed weights fall |
| QLoRA | A LoRA adapter trained on top of a frozen 4-bit base model |
| Distillation (teacher, student) | A large model labels the data; a small model learns from those labels |
| DPO | Learning from pairs: make the preferred reply more likely than the rejected one |
| Reference model | The frozen starting point that DPO measures every change against |
| GRPO | Sample a group of replies, score each, reinforce those above the group's average |
| Reward hacking | Earning the reward without doing the task |
| Catastrophic forgetting | Losing earlier abilities while learning a new task |
| Merging | Folding an adapter into the weights, or combining several fine-tunes into one |
| Manifest, model card | A machine-readable record of how a model was made / prose on its use and limits |

---

## 8.1 The Customization Spectrum

> **In plain words.** There are many ways to make a general model do your job. Prompting and retrieval
> change what the model reads; fine-tuning changes the model itself. Each step down that list costs more
> and takes longer to try, so start with the cheapest and move on only when an evaluation shows it has
> stopped improving. The short version: retrieve facts, fine-tune behavior.

There are several ways to make a general model do your job, and they differ in what they change. Some
change the **input**: the instructions, examples and documents the model reads. Others change the
**weights**, so that the model behaves differently whatever it reads. They are ordered here by cost and
by how long a change takes to try:

| Method | What changes | Data needed | Time to try a change | Typical use |
|---|---|---|---|---|
| Prompting (Chapter 4) | The instructions | A few examples to test with | Minutes | Any task the model can already do when asked |
| Few-shot examples (§4.3) | The examples in the prompt | Tens of labelled examples | Minutes | Formats and label boundaries that are easier to show than describe |
| RAG (Chapter 6) | The documents in the prompt | A corpus | Hours to days | Knowledge the model lacks, changes often or must be cited |
| Parameter-efficient fine-tuning (§8.5–8.7) | A small set of added weights | Hundreds to tens of thousands of examples | Hours | Behavior, format and skills, on top of a frozen base model |
| Full fine-tuning (§8.4) | All the weights | Thousands of examples or more | Hours to days, on several GPUs | Large shifts in behavior, or the most quality from a small model |
| Continued pretraining | All the weights, on raw text | Millions to billions of tokens | Days to weeks | A new language or a specialized domain's vocabulary and style |
| Pretraining (Chapter 3) | Everything | Trillions of tokens | Months | Foundation-model labs only |

Each step down the table costs more and makes each change slower to try, so start at the top and move
down only when an evaluation shows that the current step has stopped improving.

```mermaid
flowchart TB
    S["A task the model<br/>does not do well enough"] --> P("Does better prompting<br/>reach the target?")
    P -- "yes" --> PR["Ship the prompt"]
    P -- "no" --> K("Is the gap missing<br/>or changing knowledge?")
    K -- "yes" --> R["RAG<br/>(Chapter 6)"]
    K -- "no: behavior,<br/>format, skill,<br/>cost or latency" --> D("Hundreds of good examples<br/>and an evaluation set?")
    D -- "no" --> DATA["Build the evaluation set<br/>and the data first<br/>(§8.8, §8.9)"]
    D -- "yes" --> FT["Fine-tune with LoRA;<br/>full fine-tuning only<br/>if LoRA falls short"]
    R --> BOTH("Does the model still<br/>misuse the retrieved context?")
    BOTH -- "yes" --> FT
```

*Figure 8.1 — Choosing between prompting, RAG and fine-tuning. Fine-tuning addresses behavior; retrieval
addresses knowledge; many production systems end up with both.*

Read the figure from the top. Better prompting is always the first experiment, because it is the cheapest
to try and to undo. If prompting falls short, ask what is missing. Missing or changing **knowledge**
points
to retrieval, whose documents can be updated in minutes and cited in the answer. A missing **behavior**
points to fine-tuning: a format, a style, a classification boundary, a skill the model cannot learn from a
few examples in the prompt, or the need to do the job with a smaller, cheaper model. Fine-tuning needs a
training set and an evaluation set, so if neither exists, building them is the next step, not training.
The last box covers a common combination: a RAG system whose model ignores or misreads its context can be
fine-tuned to use retrieved passages better (§8.15).

### What fine-tuning is good at

- **Consistent behavior without long prompts.** A format, a tone or a decision rule that took a page of
  instructions and examples can move into the weights. Every request then sends a shorter prompt, which
  cuts cost and latency, and the behavior no longer depends on the model reading the instructions
  correctly.
- **Narrow tasks with a small model.** A fine-tuned small model often matches a much larger prompted model
  on one task, at a fraction of the serving cost. Distillation (§8.9) is the usual way to build its
  training set.
- **Skills that examples in a prompt cannot teach.** Classification boundaries with many cases, domain
  conventions, structured extraction from messy inputs, tool-calling formats a base model gets wrong.
- **Style and preferences.** Preference optimization (§8.11) changes how a model answers (length, tone,
  refusals) when the preference is easier to judge than to write down as a rule.

### What fine-tuning is bad at

- **Adding facts.** Ovadia et al. (2023) compared fine-tuning and retrieval for injecting knowledge, and
  retrieval won consistently, both for knowledge seen in pretraining and for new facts. Gekhman et al.
  (2024) found that models learn examples containing new facts more slowly than examples consistent with
  what they know, and that once learned, such examples make the model more likely to hallucinate. Facts
  belong in a retrieval index, where they can be updated and cited.
- **Anything that changes weekly.** Every change needs a new training run and a new evaluation.
- **Fixing a task without an evaluation.** Without a held-out test set and a baseline, you cannot tell
  whether a fine-tune helped, or what it broke (§8.12).

> [!IMPORTANT]
> **Interview focus:** "Would you fine-tune for this?" is the most common fine-tuning question in system
> design interviews. A strong answer starts with the evaluation and the prompting baseline, separates
> knowledge (retrieval) from behavior (fine-tuning), estimates the data and the serving cost, and names
> what the fine-tune could break.

> **Key takeaways**
> - Try in this order: prompting, few-shot examples, RAG, parameter-efficient fine-tuning, full
>   fine-tuning, continued pretraining.
> - Fine-tuning is good at consistent formats and decision rules without long prompts, narrow tasks on
>   small models, and style.
> - It is bad at adding facts (retrieval beat it in Ovadia et al., 2023), at anything that changes weekly,
>   and at anything without an evaluation.
> - The first question is always: what does the prompted baseline score, and how will the fine-tune be
>   measured against it?

---

## 8.2 Pretraining, Fine-Tuning and Transfer Learning

> **In plain words.** A chat model has already been through several training stages: pretraining gave it
> knowledge, supervised fine-tuning taught it the chat format, and preference training shaped its replies.
> Your fine-tune is one more stage, far smaller than the others. It redirects what the model already does
> much more easily than it teaches what the model never learned, and it can break things along the way.

A chat model reaches you after several training stages, and your fine-tune is one more stage on top.
Knowing what each stage contributed tells you what a fine-tune can and cannot change.

```mermaid
flowchart LR
    PT["Pretraining<br/>next-token prediction<br/>on trillions of tokens"] --> MT["Mid-training<br/>curated, long-context,<br/>code and math data"]
    MT --> SFT["Supervised fine-tuning<br/>instructions and replies,<br/>chat template"]
    SFT --> PO["Preference optimization<br/>and RL: RLHF, DPO,<br/>GRPO on verifiable tasks"]
    PO --> YOU["Your fine-tune<br/>a task, a format,<br/>a style, a domain"]
```

*Figure 8.2 — The training stages behind an instruction-tuned model. Each stage starts from the weights
of the previous one; yours is the last and by far the smallest.*

From left to right:

- **Pretraining** gives the model its knowledge and its language ability (Chapter 3).
- **Mid-training**, sometimes called annealing, continues pretraining on curated data, such as longer
  documents, code and math, near the end of the run.
- **Supervised fine-tuning (SFT)** teaches the chat format and instruction following from examples of
  instructions and replies (§8.3).
- **Preference optimization and RL** shape which replies the model prefers: helpfulness, safety, style,
  and correctness on tasks whose answers can be checked (§8.11).

Your fine-tune uses the same methods on far less data. It can redirect behavior the model already has
much more easily than it can add knowledge the model never learned (§8.1).

### Base or instruct?

Most open models are released in two versions: the **base** model after pretraining, and the **instruct**
(or chat) model after post-training. Fine-tune the instruct model when your task is conversational or
instruction-shaped and you will use its chat template, as this chapter does. It already follows
instructions, so a few hundred examples go a long way. Fine-tune the base model for continued pretraining
on raw domain text, when you need a chat format of your own, or when the instruct model's safety tuning
and style get in the way of a legitimate narrow task. In that case, expect to supply the
instruction-following data yourself.

### Transfer learning

Fine-tuning is one form of **transfer learning**: reusing what a model learned on one task for another.
There are three ways to do it, in increasing order of what they change:

| Approach | What trains | When it fits | Example in this course |
|---|---|---|---|
| Feature extraction | A small head on frozen representations | Classification, regression, retrieval with a strong encoder | A logistic regression on sentence embeddings (§8.9) |
| Parameter-efficient fine-tuning | Added weights such as LoRA matrices; the base stays frozen | Generative tasks; several tasks sharing one base model | The TREC adapters of §8.10 |
| Full fine-tuning | Every weight | Large shifts in behavior, and enough data and compute | The cost comparison of §8.4 |

Feature extraction is underrated. For a classification task, an embedding model plus a linear classifier
trains in seconds on a CPU, serves in milliseconds, and cannot forget anything, because nothing in the
encoder changes. Try it before fine-tuning a generative model to emit labels. Section 8.9 compares the
two on the same task.

### What fine-tuning can break

Training on a narrow task moves weights that the rest of the model's behavior also depends on. The
classic name for the damage is **catastrophic forgetting**: performance on earlier tasks drops as the
model fits the new one. In LLM fine-tuning, the damage often shows up as narrower behavior rather than
lost facts. The model answers everything in the trained format, follows other instructions less well, or
loses some of its safety tuning. Qi et al. (2023) found that fine-tuning an aligned model on a handful of
harmful examples, and even on benign data, degraded its safety behavior. Parameter-efficient methods
reduce the damage but do not prevent it. Biderman et al. (2024) found that LoRA learns less than full
fine-tuning on code and math, and also forgets less outside the target domain. Section 8.12 measures what
our fine-tune changed outside its task.

> **Key takeaways**
> - Fine-tune the instruct model for chat-shaped tasks, and the base model for continued pretraining or a
>   chat format of your own.
> - Transfer learning comes in three strengths: feature extraction (a small head on frozen
>   representations), PEFT, and full fine-tuning. For classification, try feature extraction first.
> - Fine-tuning can cause forgetting, narrower behavior and weaker safety, even on benign data. LoRA
>   forgets less but also learns less (Biderman et al., 2024).

---

## 8.3 Supervised Fine-Tuning and Instruction Tuning

> **In plain words.** Supervised fine-tuning is ordinary next-token training on example conversations: the
> model learns to write the assistant's replies. Two details decide whether it works. The training
> conversations must use exactly the chat template and system prompt that serving will use. And the loss
> should grade only the reply, including the end-of-turn token that teaches the model to stop.

**Supervised fine-tuning (SFT)** continues training with the pretraining objective, next-token
cross-entropy (§1.8), on examples of the behavior you want. For a chat model, an example is a
conversation, and the model learns to produce the assistant's turns given everything before them.
Instruction tuning is SFT on a broad mix of instructions and replies, the stage that turns a base model
into an assistant (Ouyang et al., 2022; §3.7). Task fine-tuning, as in this chapter, uses the same
mechanics on
one task.

### Data formats

TRL's `SFTTrainer` accepts four shapes of dataset and handles each differently:

| Format | One row looks like | Loss is computed on |
|---|---|---|
| Language modeling | `{"text": "..."}` | Every token |
| Prompt-completion | `{"prompt": "...", "completion": "..."}` | The completion only (by default) |
| Conversational | `{"messages": [{"role": ..., "content": ...}, ...]}` | Every token, or the assistant turns with `assistant_only_loss=True` |
| Conversational prompt-completion | `{"prompt": [messages], "completion": [messages]}` | The completion only (by default) |

For conversational data, the trainer renders each conversation with the tokenizer's **chat template**
(§3.4), the same function that formats prompts at inference. This is the first rule of SFT: **train and
serve with the same template, and the same system prompt**. A model fine-tuned on one rendering of the
conversation and served with another sees inputs unlike anything it was trained on. Its outputs degrade
without an error message: a missing system prompt, a different template version, or an extra newline
before the assistant turn can each cost accuracy. Section 8.12 measures how much a different prompt costs
our fine-tuned model.

### Loss masking

In a typical example, most tokens belong to the prompt: the system prompt, the instructions, the user's
question. If the loss covers every token, most of the gradient goes into learning to reproduce prompts
that the model will only ever read. With **assistant-only loss** (or completion-only loss), the labels of
prompt tokens are set to $-100$, which the cross-entropy ignores, and only the reply is learned. TRL
implements it for conversational data with a *training* copy of the chat template that marks the
assistant's turn with `{% generation %}` tags, from which the tokenizer returns a mask.

One token deserves special attention: the **end-of-turn token** that closes the assistant's reply
(`<|im_end|>` for Qwen). It must be inside the mask. Otherwise the model never learns to stop, which the
training loss does not reveal. TRL checks the template and warns when the token is left out.

The listing shows the mask for one training example and then measures what masking is worth: the same
300 examples trained with the loss on the reply only (the adapter from §8.10) and with the loss on every
token.

```python
"""loss_mask.py — which tokens assistant-only loss trains, and what training on every token does instead."""
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM
from trl.chat_template_utils import get_training_chat_template

from sft_lora import report, tok, train_lora
from trec import INSTRUCTION, LABELS, MODEL, accuracy_on_test, label_of, messages, train_split

rows = train_split(300)
examples = [messages(r["text"], LABELS[label_of(r)]) for r in rows]

# 1. The mask TRL builds: its training copy of the chat template marks the assistant turn.
template = get_training_chat_template(tok, require_prefix_preservation=False)
encoded = tok.apply_chat_template(examples[0], chat_template=template, tokenize=True, return_dict=True,
                                  return_assistant_tokens_mask=True)
pieces = [("[" + tok.decode(t) + "]") if m else tok.decode(t)
          for t, m in zip(encoded["input_ids"], encoded["assistant_masks"])]
shown = "".join(pieces).replace(INSTRUCTION, INSTRUCTION[:55] + " ...")      # shortened for printing
print("1. one example, trained tokens in brackets:\n" + shown.replace("\n", "\\n\n"))
masks = [tok.apply_chat_template(e, chat_template=template, tokenize=True, return_dict=True,
                                 return_assistant_tokens_mask=True)["assistant_masks"] for e in examples]
trained, total = sum(map(sum, masks)), sum(map(len, masks))
print(f"   over the 300 examples: {trained} of {total} tokens trained ({trained / total:.1%})")

# 2. The same 300 examples, with the loss on every token: system prompt and question included.
assistant_only = accuracy_on_test(
    PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32),
                              "adapters/trec-300"), tok)                 # trained by sft_lora.py
trainer, seconds = train_lora(examples, "trec-300-all-tokens", assistant_only_loss=False)
every_token = accuracy_on_test(trainer.model, tok)
losses = [round(h["loss"], 3) for h in trainer.state.log_history if "loss" in h]
print(f"\n2. loss on every token: {seconds / 60:.1f} min, training loss by quarter {losses}")
report("assistant-only loss", assistant_only)
report("loss on every token", every_token, assistant_only)
```

Output from our run:

```text
1. one example, trained tokens in brackets:
<|im_start|>system\n
Classify the question by the type of answer it expects. ...<|im_end|>\n
<|im_start|>user\n
How many miles is it from NY to Austria ?<|im_end|>\n
<|im_start|>assistant\n
[number][<|im_end|>][\n
]
   over the 300 examples: 900 of 17113 tokens trained (5.3%)

2. loss on every token: 19.7 min, training loss by quarter [1.715, 0.587, 0.462]
assistant-only loss         0.948 (0.925-0.964)
loss on every token         0.938 (0.913-0.956)   fixed   7, broke  12, McNemar p = 0.36
```

What the output shows:

- **Three tokens per example are trained.** In the example, only the label (`number`), the end-of-turn
  token `<|im_end|>` and the newline after it carry a loss. The system prompt, the template markers and
  the question are context. Over the 300 examples that is 900 of 17,113 tokens, 5.3%. The end-of-turn
  token is inside the mask, as it must be.
- **Loss on every token made no measurable difference here.** The adapter trained on every token scored
  0.938, against 0.948 with assistant-only loss: 7 questions fixed, 12 broken, McNemar p = 0.36. Its
  training loss stayed far higher (0.462 in the third quarter, against 0.084 for the assistant-only run in
  §8.10) because it includes the questions, which no model can predict well. Both 300-example runs log
  three times: their 114 steps end just before the fourth logging point, step 116.
- **Why the difference is small on this task.** The loss is a mean over the trained tokens. Trained on
  every token, an example's loss is averaged over about 57 tokens instead of 3, so the reply's share of
  each update is about 19 times smaller. A one-token reply is easy to learn, and three epochs at a LoRA
  learning rate learned it anyway.
- **Where masking matters more.** When the prompt contains text you do not want the model to write
  (retrieved documents, users' messages with their mistakes, another system's output), loss on every token
  teaches the model to produce it. The same holds when replies are long and varied. Mask by default, and
  measure before you decide otherwise.

### Packing

Fine-tuning examples vary in length, and a batch padded to its longest example wastes compute on padding.
**Packing** concatenates several examples into one sequence of the maximum length. TRL's default packing
strategy, best-fit decreasing (`packing_strategy="bfd"`), places whole examples into sequences like items
into bins. Packed examples must not attend to each other. TRL resets the position ids at each example
boundary, and with FlashAttention (`padding_free=True`) the attention kernel keeps the examples separate.
Without such support, packing lets one example's tokens see another's, a small but real contamination.
On a CPU, with short examples like ours, packing matters little. On a GPU with long, varied examples, it
can cut training time substantially.

### Hyperparameters that matter

| Setting | Typical starting point | Notes |
|---|---|---|
| Learning rate | 1e-4 to 2e-4 for LoRA; 1e-5 to 2e-5 for full fine-tuning | TRL's SFT default (2e-5) is a full fine-tuning value; LoRA needs about ten times more |
| Epochs | 1 to 3 | More epochs on small data overfit; watch a validation loss or metric |
| Effective batch size | 16 to 128 examples | Use gradient accumulation when memory limits the per-device batch |
| Schedule | Linear warmup over a few percent of steps, then cosine or linear decay | Warmup avoids large early updates to freshly initialized adapters |
| Maximum length | The longest real example, plus margin | Truncated examples teach truncated replies; check the length distribution first (§8.8) |
| Precision | bf16 on a recent GPU; float32 on a CPU | TRL's default is bf16 mixed precision |

These are starting points, not answers. The learning rate matters most: too low and the fine-tune
changes little, too high and the model forgets more and becomes unstable. Tune it on a validation set,
never on the test set.

> [!WARNING]
> **Common mistakes**
> - **Training and serving with different templates or system prompts.** The model sees a distribution
>   at inference that it never trained on. Render both through the same code path.
> - **Loss on every token by accident.** Check the labels of one batch: prompt tokens should be $-100$.
> - **An end-of-turn token outside the mask.** The model rambles past its answer at inference, while the
>   training loss looks healthy.
> - **Truncation at a maximum length shorter than the examples.** The model learns replies that end
>   mid-sentence.
> - **Copying hyperparameters between full fine-tuning and LoRA.** Their good learning rates differ by
>   about an order of magnitude.

> **Key takeaways**
> - For conversations, TRL's `assistant_only_loss=True` grades only the assistant turns.
> - In the TREC data, 3 tokens per example are trained (the label, `<|im_end|>` and a newline): 900 of
>   17,113 tokens, 5.3%.
> - Loss on every token scored 0.938 against 0.948 (p = 0.36): no measurable harm on this one-word task,
>   but mask by default.
> - LoRA needs about ten times TRL's default SFT learning rate: 2e-4, not 2e-5. Tune it on a validation
>   set.

---

## 8.4 Full Fine-Tuning: Memory, Time and Parallelism

> **In plain words.** Training needs far more memory than running a model. For every weight, AdamW in
> mixed precision keeps about 16 bytes of weights, gradients and optimizer state, before any activations.
> When one device is too small or too slow, data parallelism copies the model to every device, and
> sharding (FSDP, ZeRO) splits it across them.

Full fine-tuning updates every weight. It can move a model further than any parameter-efficient method,
and it is the reference against which the others are judged. Its cost is memory: for every parameter,
training keeps much more than the parameter itself.

### Where the memory goes

With the AdamW optimizer in mixed precision, the usual setup on GPUs, each parameter costs:

| Item | Bytes per parameter | Why |
|---|---|---|
| Weights in bf16 | 2 | Used in the forward and backward passes |
| Gradients in bf16 | 2 | One per weight, from the backward pass |
| Master weights in float32 | 4 | Updates are too small to apply to bf16 weights directly |
| Adam's first moment ($m$) | 4 | Running mean of the gradients (§1.8) |
| Adam's second moment ($v$) | 4 | Running mean of the squared gradients |
| **Total** | **16** | Before activations |

A 7B model therefore needs about 112 GB for weights and optimizer state alone, more than one 80 GB GPU
holds, before any activations. **Activations**, the intermediate results the backward pass needs, grow
with batch size, sequence length and depth. **Activation checkpointing** (also called gradient
checkpointing) stores only some of them and recomputes the rest during the backward pass, trading about
20 to 30% more compute for a large cut in activation memory. The parameter-efficient methods of §8.5
attack the other terms: frozen weights need no gradients and no optimizer state.

The listing measures one training step of Qwen2.5-0.5B in float32 on a CPU, with full fine-tuning and
with LoRA, each in a fresh process so that the peak memory belongs to one configuration. It then applies
the table above to larger models.

```python
"""full_vs_lora.py — what a training step costs: full fine-tuning against LoRA, measured and extrapolated."""
import json
import subprocess
import sys
import time

import psutil
import torch

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def peak_mb() -> float:
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):                       # Windows
        return info.peak_wset / 2**20
    import resource                                      # Linux reports kilobytes, macOS bytes
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def measure(mode: str) -> dict:
    """One configuration, in a fresh process so that its peak memory is its own."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    loaded = peak_mb()
    if mode == "LoRA r=16":
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear",
                                                 task_type="CAUSAL_LM"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-5)
    torch.manual_seed(0)
    ids = torch.randint(0, 150_000, (8, 64))             # a batch of 8 sequences of 64 tokens
    times = []
    for _ in range(4):
        start = time.perf_counter()
        model(input_ids=ids, labels=ids).loss.backward()
        opt.step()
        opt.zero_grad()
        times.append(time.perf_counter() - start)
    state = sum(t.numel() * t.element_size() for s in opt.state.values() for t in s.values() if t.dim())
    return {"trainable": sum(p.numel() for p in trainable), "optimizer MB": state / 2**20,
            "loaded MB": loaded, "peak MB": peak_mb(), "s/step": min(times[1:])}


if __name__ == "__main__" and len(sys.argv) > 1:
    print(json.dumps(measure(sys.argv[1])))
elif __name__ == "__main__":
    print(f"1. Qwen2.5-0.5B, float32, AdamW, batch 8 x 64 tokens\n   {'':<14}{'trainable':>12}"
          f"{'optimizer state':>17}{'peak memory':>13}{'after loading':>15}{'time/step':>11}")
    for mode in ("full", "LoRA r=16"):
        out = subprocess.run([sys.executable, __file__, mode], capture_output=True, text=True, check=True)
        r = json.loads(out.stdout.strip().splitlines()[-1])
        print(f"   {mode:<14}{r['trainable'] / 1e6:>10.1f} M{r['optimizer MB']:>14.0f} MB"
              f"{r['peak MB'] / 1024:>10.1f} GB{r['loaded MB'] / 1024:>12.1f} GB{r['s/step']:>9.1f} s")

    # 2. The same arithmetic for larger models, weights and optimizer only (activations come on top).
    print(f"\n2. {'bytes per parameter':<44}{'0.5B':>8}{'7B':>8}{'70B':>8}")
    for name, per_param in (("full, mixed precision: 2 + 2 + 8 + 4 (master)", 16),
                            ("LoRA on a 16-bit base: 2 (+ the adapter)", 2),
                            ("QLoRA on an NF4 base: 0.52 (+ the adapter)", 4.127 / 8)):
        print(f"   {name:<44}" + "".join(f"{n * per_param / 2**30:>7.1f}G" for n in (0.5e9, 7e9, 70e9)))
```

Output from our run:

```text
1. Qwen2.5-0.5B, float32, AdamW, batch 8 x 64 tokens
                    trainable  optimizer state  peak memory  after loading  time/step
   full               494.0 M          3769 MB       8.4 GB         2.2 GB     15.8 s
   LoRA r=16            8.8 M            67 MB       4.5 GB         2.2 GB      7.2 s

2. bytes per parameter                             0.5B      7B     70B
   full, mixed precision: 2 + 2 + 8 + 4 (master)    7.5G  104.3G 1043.1G
   LoRA on a 16-bit base: 2 (+ the adapter)        0.9G   13.0G  130.4G
   QLoRA on an NF4 base: 0.52 (+ the adapter)      0.2G    3.4G   33.6G
```

What the output shows:

- **The optimizer state follows the trainable count exactly.** AdamW keeps two float32 numbers per
  trainable parameter: 494.0 million × 8 bytes = 3,769 MB (counting $2^{20}$ bytes as a megabyte, as the
  listing does), the measured value. LoRA's 8.8 million trainable parameters need 67 MB, 56 times less.
- **Peak memory halves, no more.** Full fine-tuning peaked at 8.4 GB: 1.8 GB of float32 weights, as much
  again for their gradients, 3.7 GB of optimizer state, and the activations. LoRA peaked at 4.5 GB. The
  frozen weights must still be in memory, and the activations of every layer are still kept, because the
  backward pass has to run through the whole network to reach the adapters. (The 2.2 GB after loading is
  the 1.8 GB of weights plus the Python process and its libraries.)
- **A step takes half the time, not a fiftieth.** 15.8 s against 7.2 s. LoRA skips the gradients of the
  frozen weights and the update of 494 million parameters, but the forward pass and the backward pass
  through the activations remain.
- **The extrapolation shows why QLoRA mattered.** Full fine-tuning of a 7B model needs 104 GiB for
  weights, gradients and optimizer state (the 112 GB of the table above, in units of $2^{30}$ bytes). The
  frozen 16-bit base of LoRA needs 13 GiB, and an NF4 base 3.4 GiB, within reach of a single consumer GPU.
  A 70B model in NF4 needs 34 GiB, one 48 GB GPU. The adapter, its optimizer state and the activations
  come on top of each figure.

### Training on more than one device

When one device is too slow or too small, training is split across several. There are three families of
splitting, usually combined for the largest models:

- **Data parallelism.** Every device holds a full copy of the model and processes a different part of each
  batch. After the backward pass, an **all-reduce** averages the gradients across devices, so that every
  copy applies the same update. PyTorch's `DistributedDataParallel` (DDP) overlaps that communication with
  the backward pass. Speed scales with the number of devices; memory per device does not shrink.
- **Sharded data parallelism.** The ZeRO technique (Rajbhandari et al., 2020) removes the redundancy: each
  of $N$ devices keeps only $1/N$ of the optimizer state (stage 1), of the gradients (stage 2) and of the
  weights themselves (stage 3). Each layer's full weights are gathered just before they are needed and
  released afterwards. PyTorch's **FSDP** (Fully Sharded Data Parallel) implements stage 3, and DeepSpeed
  implements all three. Per-device memory for the 16-byte state drops to about $16/N$ bytes per parameter,
  at the cost of more communication.
- **Model parallelism.** Tensor parallelism splits individual matrix multiplications across devices
  (Megatron-LM, Shoeybi et al., 2019). Pipeline parallelism places different layers on different devices
  and streams micro-batches through them. Both are for models too large for sharded data parallelism
  alone.

```mermaid
flowchart TB
    subgraph DDP["DDP: replicate"]
        direction LR
        D0["Device 0<br/>all weights, all grads,<br/>all optimizer state"] <-->|"all-reduce<br/>gradients"| D1["Device 1<br/>all weights, all grads,<br/>all optimizer state"]
    end
    subgraph FSDP["FSDP / ZeRO-3: shard"]
        direction LR
        F0["Device 0<br/>half of each layer's weights,<br/>grads and optimizer state"] <-->|"all-gather weights,<br/>reduce-scatter grads"| F1["Device 1<br/>the other half"]
    end
```

*Figure 8.3 — Data parallelism replicates the model and averages gradients; fully sharded data
parallelism splits every layer's weights, gradients and optimizer state, and gathers each layer only
while it computes.*

In both schemes, each device processes its share of the batch. The difference is what each device
stores. DDP keeps everything everywhere and communicates only gradients. FSDP keeps $1/N$ of everything
and communicates weights as well, gathering each layer just before its forward and backward computations
and scattering its gradients afterwards.

Neither needs a GPU to understand. The listing runs both on two CPU processes, using the `gloo`
communication backend, and checks that two processes with half a batch each end with the same weights as
one process with the whole batch.

```python
"""ddp_demo.py — data parallelism and sharding on a CPU: two processes reproduce one process's training."""
import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.nn.parallel import DistributedDataParallel as DDP

STEPS, BATCH = 20, 16
torch.manual_seed(1)
X, Y = torch.randn(STEPS * BATCH, 32), torch.randn(STEPS * BATCH, 1)


def make_model() -> nn.Module:
    torch.manual_seed(0)                                 # every process starts from the same weights
    return nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 1))


def train(model: nn.Module, rank: int = 0, world: int = 1) -> nn.Module:
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for step in range(STEPS):
        batch = slice(step * BATCH, (step + 1) * BATCH)
        x, y = X[batch][rank::world], Y[batch][rank::world]          # each process gets its share
        loss = nn.functional.mse_loss(model(x), y)
        opt.zero_grad()
        loss.backward()                                  # DDP averages gradients across processes here
        opt.step()
    return model


def worker(rank: int, world: int, init_file: str, mode: str, single: dict, results) -> None:
    dist.init_process_group("gloo", init_method=f"file:///{init_file}", rank=rank, world_size=world)
    if mode == "ddp":
        model = train(DDP(make_model()), rank, world).module            # a full copy on every process
        local = sum(p.numel() for p in model.parameters())
        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    else:
        model = make_model()
        mesh = init_device_mesh("cpu", (world,))
        for layer in model:
            if isinstance(layer, nn.Linear):
                fully_shard(layer, mesh=mesh)            # each process stores 1/world of each layer
        fully_shard(model, mesh=mesh)
        local = sum(p.to_local().numel() for p in model.parameters())
        train(model, rank, world)
        state = {k: v.full_tensor().detach().clone() for k, v in model.state_dict().items()}   # gathers
    diff = max((state[k] - single[k]).abs().max().item() for k in single)
    results.put((mode, rank, local, diff))                 # plain numbers: no shared tensors
    dist.destroy_process_group()


if __name__ == "__main__":
    single = train(make_model()).state_dict()
    total = sum(v.numel() for v in single.values())
    print(f"one process, batch {BATCH}: {total} parameters")
    results = mp.get_context("spawn").Queue()
    for mode in ("ddp", "fsdp"):
        init_file = os.path.join(tempfile.mkdtemp(), "rendezvous")
        mp.spawn(worker, args=(2, init_file, mode, single, results), nprocs=2, join=True)
        for name, rank, local, diff in sorted(results.get() for _ in range(2)):
            print(f"{name.upper():<5} rank {rank}: holds {local:4d} parameters, batch {BATCH // 2}; "
                  f"max difference from one process {diff:.1e}")
```

Output from our run:

```text
one process, batch 16: 2177 parameters
DDP   rank 0: holds 2177 parameters, batch 8; max difference from one process 3.6e-06
DDP   rank 1: holds 2177 parameters, batch 8; max difference from one process 3.6e-06
FSDP  rank 0: holds 1121 parameters, batch 8; max difference from one process 3.6e-06
FSDP  rank 1: holds 1056 parameters, batch 8; max difference from one process 3.6e-06
```

What the output shows:

- **Two processes reproduce one.** After 20 AdamW steps, both DDP processes, each seeing 8 of every 16
  examples, hold weights within $3.6 \times 10^{-6}$ of the single process that saw all 16. The difference
  is rounding: averaging two half-batch gradients adds the same numbers in a different order. The
  equivalence holds because the loss is a mean and the two shares are the same size. DDP averages
  gradients across processes, so with unequal shares the examples would be weighted differently.
- **FSDP gets the same result with half the storage.** Each FSDP process held about half of the 2,177
  parameters (1,121 and 1,056) and finished at the same weights, again within $3.6 \times 10^{-6}$. FSDP
  shards each parameter along its first dimension. The first layer's 64 rows split evenly, but the output
  layer has a single row, which lands entirely on process 0. In a real model, with thousands of rows per
  matrix, the split is close to even.
- **The schemes differ in memory and communication, not in the result.** Choose DDP when a full copy of
  the model, its gradients and its optimizer state fits on each device, and FSDP or ZeRO when it does not.

In practice you rarely write this code. You launch a training script with `torchrun --nproc_per_node 8`
or `accelerate launch`, and the trainer reads the environment. With Hugging Face Accelerate, which TRL
uses, the choice between DDP, FSDP and DeepSpeed is a configuration file created by `accelerate config`,
not a code change.

> [!WARNING]
> **Common mistakes**
> - **Budgeting memory for the weights only.** Training needs about 16 bytes per parameter plus
>   activations; inference needs about 2.
> - **Per-device batch size confused with the effective batch.** The effective batch is the per-device
>   batch × gradient accumulation steps × the number of devices. Learning rates are tuned for the
>   effective batch.
> - **Different random data on each process by accident, or the same data on all.** Use a distributed
>   sampler, as the trainers do, so that each process sees a different share of every batch.
> - **Saving from every process.** Save from rank 0 only, or use the framework's checkpoint utilities,
>   which gather sharded weights correctly.

> **Key takeaways**
> - At 16 bytes per parameter, a 7B model needs about 112 GB before activations, more than one 80 GB GPU.
> - Measured on Qwen2.5-0.5B: full fine-tuning used 3,769 MB of optimizer state, 8.4 GB at peak and 15.8 s
>   per step; LoRA used 67 MB, 4.5 GB and 7.2 s.
> - LoRA halves the step time, no more: the backward pass still runs through every layer.
> - On two processes, DDP and FSDP matched one process within $3.6\times10^{-6}$. They differ in memory
>   and communication, not in the result.

---

## 8.5 Parameter-Efficient Fine-Tuning

> **In plain words.** Parameter-efficient fine-tuning freezes the pretrained model and trains a small
> add-on, usually well under 1% of the parameters. Training memory drops to little more than the weights,
> a fine-tune becomes a small file, and one base model can serve many of them. LoRA is the default add-on
> because it trains well and costs nothing extra once merged.

**Parameter-efficient fine-tuning (PEFT)** freezes the pretrained weights and trains a small number of new
or selected parameters, typically well under 1% of the model. Three things follow, and each matters in
production:

- **Memory.** Frozen weights need no gradients and no optimizer state, so training memory falls from about
  16 bytes per parameter to little more than the weights themselves (§8.4).
- **Storage and serving.** A fine-tune becomes a file of a few to a few hundred megabytes instead of a
  full copy of the model. One base model in memory can serve many such adapters, switching per request
  (§8.14).
- **Less forgetting.** The base weights do not move, and the small update has less capacity to overwrite
  what the model knew (Biderman et al., 2024). It still changes behavior, so it still needs the checks of
  §8.12.

```mermaid
flowchart TB
    IN["Input tokens"] --> PRE["Prompt tuning / prefix tuning<br/>trainable vectors prepended to<br/>the input or to every layer's keys and values"]
    PRE --> ATT["Attention: q, k, v, o projections<br/>LoRA adds B·A beside each frozen matrix;<br/>IA³ rescales k and v"]
    ATT --> AD["Adapter (Houlsby)<br/>small bottleneck MLP<br/>inserted after a sublayer"]
    AD --> MLP["MLP: gate, up, down projections<br/>LoRA beside each matrix;<br/>IA³ rescales the hidden activations"]
    MLP --> OUT["Next block"]
```

*Figure 8.4 — Where the main PEFT methods attach to a transformer block. All of them leave the original
weights untouched.*

The methods differ in where they add capacity and in whether the addition costs anything at inference:

| Method | What trains | Inference cost | Can be merged into the weights |
|---|---|---|---|
| Adapters (Houlsby et al., 2019) | Bottleneck MLPs inserted into each block | Extra layers on every forward pass | No |
| Prefix tuning (Li and Liang, 2021) | Key and value vectors prepended at every layer | Longer attention context | No |
| Prompt tuning (Lester et al., 2021) | Embeddings prepended to the input | A few more input positions | No |
| IA³ (Liu et al., 2022) | Vectors that rescale keys, values and MLP activations | Negligible | Yes |
| **LoRA** (Hu et al., 2021) | A low-rank update $BA$ beside chosen weight matrices | None once merged | Yes |
| DoRA (Liu et al., 2024) | LoRA's direction update plus a learned magnitude per output | None once merged | Yes |

LoRA has become the default for three reasons. It trains well across tasks and model sizes. It adds no
latency once merged. And its adapters are ordinary tensors that every serving engine understands. Its
variants change details rather than the idea:

- **rsLoRA** scales the update by $\alpha/\sqrt{r}$ instead of $\alpha/r$, which keeps high ranks stable
  (Kalajdzievski, 2023).
- **DoRA** separates each weight's magnitude from its direction.
- **PiSSA** initializes $A$ and $B$ from the principal singular vectors of $W$ rather than at random (Meng
  et al., 2024).
- **QLoRA** trains LoRA on top of a 4-bit base model (§8.7).

PEFT exposes most of these through the same `LoraConfig` (`use_rslora`, `use_dora`, `init_lora_weights`).

> [!TIP]
> Start with plain LoRA on all linear layers, rank 8 to 16, alpha twice the rank, and a learning rate of
> 1e-4 to 2e-4. Change one thing at a time, and only when the evaluation says that the adapter is the
> bottleneck rather than the data.

> **Key takeaways**
> - The methods: adapters, prefix and prompt tuning, IA³, LoRA and DoRA. Only IA³, LoRA and DoRA can be
>   merged into the weights.
> - LoRA's variants change details: rsLoRA (scaling by $\alpha/\sqrt{r}$), DoRA (magnitude and direction),
>   PiSSA (initialization), QLoRA (a 4-bit base).
> - A good default: LoRA on all linear layers, rank 8 to 16, alpha twice the rank, learning rate 1e-4 to
>   2e-4.

---

## 8.6 LoRA in Depth

> **In plain words.** LoRA bets that the change fine-tuning makes to a weight matrix is simple enough to
> be written as the product of two thin matrices, $B$ and $A$. Only those two train; the original matrix
> stays frozen. $B$ starts at zero, so training begins from exactly the base model, and after training the
> product $BA$ can be added into the weights once, leaving an ordinary model.

LoRA (Low-Rank Adaptation, Hu et al., 2021) rests on one observation: the change that fine-tuning makes to
a weight matrix has low **intrinsic rank**. Aghajanyan et al. (2021) showed that fine-tuning can reach
most of its quality while optimizing in a random subspace of only a few hundred to a few thousand
dimensions. So instead of learning a full update $\Delta W$ of size $d_{out} \times d_{in}$, LoRA learns
it as a product of two thin matrices:

$$
h = W x + \frac{\alpha}{r} B A x, \qquad A \in \mathbb{R}^{r \times d_{in}}, \quad B \in \mathbb{R}^{d_{out} \times r}, \quad r \ll \min(d_{in}, d_{out}).
$$

$W$ stays frozen. Only $A$ and $B$ train, which costs $r(d_{in} + d_{out})$ parameters instead of
$d_{in} d_{out}$. For a $896 \times 896$ projection in Qwen2.5-0.5B at rank 16, that is 28,672 parameters
instead of 802,816, 3.6% of the matrix.

```mermaid
flowchart LR
    X["x<br/>(d_in)"] --> W["W<br/>frozen<br/>d_out × d_in"]
    X --> A["A<br/>trainable<br/>r × d_in"]
    A --> B["B<br/>trainable, starts at 0<br/>d_out × r"]
    B --> S["× α / r"]
    W --> P(("+"))
    S --> P
    P --> H["h<br/>(d_out)"]
```

*Figure 8.5 — A LoRA layer. The input goes through the frozen matrix and, in parallel, down to rank $r$
and back up; the two results are added.*

Four details of the design matter in practice:

- **$B$ starts at zero**, so the adapted model starts out computing exactly what the base model computes.
  $A$ starts random (Kaiming-uniform in PEFT). If both started at zero, the gradients of both would be
  zero and nothing would train.
- **The scale $\alpha/r$** keeps the update's size roughly independent of the rank, so that changing $r$
  does not require retuning the learning rate from scratch. A common default is $\alpha = 2r$. rsLoRA's
  $\alpha/\sqrt{r}$ behaves better at high ranks (§8.5).
- **The update is never formed during training.** The layer computes $B(Ax)$, two thin matrix products,
  rather than $(BA)x$. After training, $BA$ can be **merged** into $W$ once, and the model then runs at
  exactly the base model's cost (§8.13).
- **Target modules decide capacity.** The original paper adapted only the attention projections. Dettmers
  et al. (2023) found that adapting every linear layer was needed to match full fine-tuning, and
  `target_modules="all-linear"` is now the usual choice.

The listing builds the layer from scratch and checks it four ways:

1. The adapted layer matches the base layer exactly at initialization.
2. Autograd's gradients match finite differences.
3. A low-rank update is learned only when the rank is high enough.
4. A merged matrix reproduces the adapted layer's outputs.

It ends with the parameter count for the real model.

```python
"""lora_layer.py — a LoRA linear layer from scratch: no change at start, a gradient check, rank, merging."""
import math

import torch
from torch import nn
from transformers import AutoConfig

torch.manual_seed(0)


class LoRALinear(nn.Module):
    """y = W x + b + (alpha / r) * B A x. W and b are frozen; only A (r x in) and B (out x r) train."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base.requires_grad_(False)
        dtype = base.weight.dtype
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=dtype))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=dtype))   # zero: starts as the base
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))                  # nn.Linear's initialization
        self.scale = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * (x @ self.A.T) @ self.B.T             # never forms B @ A

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        """A plain Linear with W + (alpha / r) B A: the same function, no extra cost at inference."""
        out = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None,
                        dtype=self.base.weight.dtype)
        out.weight.copy_(self.base.weight + self.scale * self.B @ self.A)
        if self.base.bias is not None:
            out.bias.copy_(self.base.bias)
        return out


# 1. At initialization the layer computes exactly what the base layer computes.
base = nn.Linear(64, 32, dtype=torch.float64)
lora = LoRALinear(base, r=4)
x = torch.randn(10, 64, dtype=torch.float64)
print("1. max |LoRA(x) - base(x)| at initialization:", (lora(x) - base(x)).abs().max().item())
print(f"   trainable {sum(p.numel() for p in lora.parameters() if p.requires_grad)} of "
      f"{sum(p.numel() for p in lora.parameters())} parameters")


# 2. Gradient check: autograd's gradients for A and B against finite differences, in float64.
def f(x, A, B):
    return base(x) + lora.scale * (x @ A.T) @ B.T


A = torch.randn(4, 64, dtype=torch.float64, requires_grad=True)
B = torch.randn(32, 4, dtype=torch.float64, requires_grad=True)       # nonzero, so A gets a gradient too
print("2. gradcheck(A, B):", torch.autograd.gradcheck(f, (x.requires_grad_(), A, B)))


# 3. Rank: fit a layer whose target differs from the frozen weights by a rank-2 update.
target = nn.Linear(64, 32, dtype=torch.float64)
with torch.no_grad():
    target.weight.copy_(base.weight + 0.5 * torch.randn(32, 2, dtype=torch.float64)
                        @ torch.randn(2, 64, dtype=torch.float64))
    target.bias.copy_(base.bias)
data = torch.randn(2048, 64, dtype=torch.float64)
with torch.no_grad():
    y = target(data)
for r in (1, 2, 8):
    torch.manual_seed(0)
    layer = LoRALinear(base, r=r, alpha=2 * r)
    opt = torch.optim.Adam([layer.A, layer.B], lr=1e-2)
    for step in range(1500):
        loss = ((layer(data) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"3. rank {r}: final mean squared error {loss.item():.2e}")

# 4. Merging: one matrix multiply instead of three, same outputs.
merged = layer.merged()
print("4. max |merged(x) - LoRA(x)|:", (merged(x) - layer(x)).abs().max().item())

# 5. What LoRA costs on a real model: r x (in + out) per adapted matrix.
cfg = AutoConfig.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
h, inter = cfg.hidden_size, cfg.intermediate_size
kv = cfg.num_key_value_heads * h // cfg.num_attention_heads     # grouped-query attention: small K, V
shapes = {"q_proj": (h, h), "k_proj": (h, kv), "v_proj": (h, kv), "o_proj": (h, h),
          "gate_proj": (h, inter), "up_proj": (h, inter), "down_proj": (inter, h)}
for r in (8, 16, 64):
    per_layer = sum(r * (i + o) for i, o in shapes.values())
    print(f"5. Qwen2.5-0.5B, r={r:<2} on all {len(shapes)} linear layers of {cfg.num_hidden_layers} blocks: "
          f"{per_layer * cfg.num_hidden_layers / 1e6:.2f} M trainable parameters")
```

Output from our run:

```text
1. max |LoRA(x) - base(x)| at initialization: 0.0
   trainable 384 of 2464 parameters
2. gradcheck(A, B): True
3. rank 1: final mean squared error 7.41e+00
3. rank 2: final mean squared error 1.77e-07
3. rank 8: final mean squared error 2.93e-07
4. max |merged(x) - LoRA(x)|: 7.105427357601002e-15
5. Qwen2.5-0.5B, r=8  on all 7 linear layers of 24 blocks: 4.40 M trainable parameters
5. Qwen2.5-0.5B, r=16 on all 7 linear layers of 24 blocks: 8.80 M trainable parameters
5. Qwen2.5-0.5B, r=64 on all 7 linear layers of 24 blocks: 35.19 M trainable parameters
```

What the output shows:

- **Zero change at the start, exactly.** With $B = 0$, the adapted layer's output equals the base layer's
  to the last bit. Only 384 of the layer's 2,464 parameters train; the other 2,080 belong to the frozen 64
  × 32 matrix and its bias.
- **The gradients are right.** `gradcheck` compares autograd's gradients for $A$ and $B$ with
  finite-difference estimates in float64 and finds them equal within tolerance. Run the same check on any
  layer you write by hand before training with it.
- **Rank is capacity.** The target differs from the frozen weights by a rank-2 update. A rank-1 adapter
  cannot represent it and stalls at a mean squared error of 7.4. Ranks 2 and 8 fit it to about $10^{-7}$,
  and rank 8 does no better than rank 2. Extra rank beyond what the update needs buys nothing, which is
  the LoRA paper's observation in miniature.
- **Merging is exact.** The merged matrix $W + (\alpha/r)BA$ reproduces the adapter's outputs to $7 \times
  10^{-15}$, the rounding error of float64. A merged model is the same function at the base model's cost.
- **On the real model, rank 16 on every linear layer trains 8.8 million parameters,** 1.8% of
  Qwen2.5-0.5B's 494 million. PEFT reports the same count for the configuration used in §8.10. Rank 64
  would train 35 million, still about 7%.

### Choosing the settings

| Setting | What it controls | Starting point |
|---|---|---|
| `r` | Capacity of the update | 8 to 16; raise it for large distribution shifts, if the evaluation says so |
| `lora_alpha` | Scale of the update | 2 × `r` |
| `lora_dropout` | Dropout on the adapter's input | 0.05 to 0.1 for small datasets, 0 for large ones |
| `target_modules` | Which matrices get adapters | `"all-linear"` |
| `modules_to_save` | Layers trained in full and saved with the adapter | The embeddings and output layer when you add tokens (§8.8) |
| Learning rate | Step size | 1e-4 to 2e-4 with AdamW |

Rank matters less than people expect. The LoRA paper found very small ranks, even 1, competitive on the
GPT-3 tasks it tested. When an adapter underfits, more data or a better learning rate usually helps more
than
a higher rank.

> [!WARNING]
> **Common mistakes**
> - **Initializing $B$ randomly in a hand-written layer.** The model starts away from the pretrained
>   function, and the first steps undo the pretraining instead of adapting it.
> - **Adapting only the attention projections out of habit.** It halves the capacity for little saving.
>   Measure before you restrict the target modules.
> - **Merging into quantized weights.** Merge into a 16-bit copy of the base model, then quantize the
>   result (§8.14). Merging into 4-bit weights rounds the update away.
> - **Forgetting that the adapter belongs to its base model.** An adapter trained on one checkpoint is
>   meaningless on another, even one with the same architecture. Record the base model and its revision
>   with the adapter. PEFT writes the base model's name to `adapter_config.json`; pin its revision too.

> **Key takeaways**
> - A LoRA update costs $r(d_{in}+d_{out})$ parameters instead of $d_{in}d_{out}$. Rank 16 on all of
>   Qwen2.5-0.5B's linear layers trains 8.8 million of 494 million parameters (1.8%).
> - $B=0$ at the start makes the adapted layer match the base exactly; the scale $\alpha/r$ keeps the
>   update's size stable across ranks.
> - Rank is capacity: a rank-2 change could not be fitted at rank 1 (error 7.4), and rank 8 did no better
>   than rank 2.
> - Merging is exact up to rounding ($7\times10^{-15}$ in float64).
> - Check a hand-written layer with `gradcheck` before training with it.

---

## 8.7 QLoRA and 4-Bit NormalFloat

> **In plain words.** QLoRA stores the frozen base model in 4 bits and trains an ordinary LoRA adapter on
> top. Its 4-bit format, NF4, places its 16 levels where normally distributed weights actually fall,
> crowded near zero, so the same 4 bits lose less than evenly spaced levels do.

LoRA removes the gradients and optimizer state of the frozen weights, but the weights themselves remain,
2 bytes per parameter in 16-bit. **QLoRA** (Dettmers et al., 2023) shrinks them too: it stores the frozen
base model in 4 bits and trains a 16-bit LoRA adapter on top. The weights are dequantized block by block
inside each matrix multiplication. Gradients flow through them to the adapter but never update them. With
three further techniques, the authors fine-tuned a 65-billion-parameter model on a single 48 GB GPU and
matched 16-bit fine-tuning on their benchmarks:

- **4-bit NormalFloat (NF4)**, a data type designed for normally distributed weights;
- **double quantization**, which quantizes the quantization scales themselves;
- **paged optimizers**, which move optimizer state to CPU memory during memory spikes.

### NF4

Chapter 3 (§3.10) quantized weights with **round-to-nearest** onto evenly spaced integer levels, scaled
per
group. Evenly spaced levels suit uniformly distributed values, but pretrained weights are roughly normally
distributed. Most values sit near zero, where an even grid is too coarse, and few sit in the tails, where
levels go unused. NF4 places its 16 levels at **quantiles of the standard normal distribution**, so that
each level is used about equally often when the weights in a block are normal. The levels are scaled to
$[-1, 1]$, and an exact zero is included. Each block of 64 weights is divided by its absolute maximum,
every value is rounded to the nearest level, and the 4-bit index of that level is stored with one scale
per block.

The scales add up: one 32-bit scale per 64 weights costs 0.5 bits per weight, an eighth of the 4-bit
budget. **Double quantization** stores those scales in 8 bits, with one 32-bit second-level scale per 256
of them, which brings the overhead down to about 0.127 bits per weight.

The listing builds NF4 from its definition and compares it with int4 at the same block size, first by
reconstruction error and then by WikiText-2 perplexity, using Chapter 3's harness. It then simulates
QLoRA: it rounds Qwen2.5-0.5B's projections to NF4 and trains the same LoRA adapter as §8.10 on top.

```python
"""nf4.py — QLoRA's 4-bit NormalFloat from scratch, int4 at the same block size, and QLoRA simulated."""
import math

import torch
from datasets import load_dataset
from peft import PeftModel
from scipy.stats import norm
from transformers import AutoModelForCausalLM, AutoTokenizer

from sft_lora import report, train_lora
from trec import LABELS, MODEL, accuracy_on_test, label_of, messages, train_split

BLOCK = 64                                              # QLoRA's block size: one scale per 64 weights


def nf4_levels() -> torch.Tensor:
    """16 levels at quantiles of N(0, 1): 8 positive, 7 negative and an exact zero, scaled to [-1, 1]."""
    offset = 0.9677083                                  # the value bitsandbytes uses for 4 bits
    positive = norm.ppf(torch.linspace(offset, 0.5, 9)[:-1].numpy())
    negative = -norm.ppf(torch.linspace(offset, 0.5, 8)[:-1].numpy())
    levels = torch.tensor(sorted([*positive, 0.0, *negative]), dtype=torch.float32)
    return levels / levels.abs().max()


INT4 = torch.arange(-7, 8, dtype=torch.float32) / 7     # symmetric int4: 15 evenly spaced levels
NF4 = nf4_levels()


def blockwise(w: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """Scale each block of 64 by its absolute maximum, round to the nearest level, scale back."""
    blocks = w.reshape(-1, BLOCK)
    absmax = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    index = ((blocks / absmax).unsqueeze(-1) - levels).abs().argmin(-1)    # the 4-bit codes you would store
    return (levels[index] * absmax).reshape(w.shape)


def projections(model):
    for layer in model.model.layers:
        yield from (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj,
                    layer.self_attn.o_proj, layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)


@torch.no_grad()
def quantize_(model, levels: torch.Tensor):
    """Round every attention and MLP projection of a model in place (embeddings and norms stay exact)."""
    for lin in projections(model):
        lin.weight.copy_(blockwise(lin.weight, levels))
    return model


def quantized_model(levels: torch.Tensor | None):
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    return model if levels is None else quantize_(model, levels)


def perplexity(m, ids: torch.Tensor) -> float:
    nll, count = 0.0, 0
    for i in range(0, ids.shape[1], 512):
        chunk = ids[:, i:i + 512]
        nll += m(input_ids=chunk, labels=chunk).loss.item() * (chunk.shape[1] - 1)
        count += chunk.shape[1] - 1
    return math.exp(nll / count)


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    levels = [round(v, 3) for v in NF4.tolist()]
    print(f"1. NF4 levels: {levels[:8]}\n               {levels[8:]}")
    model = quantized_model(None)
    for name, levels in (("int4", INT4), ("NF4", NF4)):
        errors = [((blockwise(lin.weight, levels) - lin.weight).norm() / lin.weight.norm()).item()
                  for lin in projections(model)]
        print(f"   {name:<5} blocks of {BLOCK}: mean relative error over all projections "
              f"{sum(errors) / len(errors):.4f}")

    # 2. Perplexity on the first 16,384 tokens of WikiText-2, as in Chapter 3 (§3.10).
    tok = AutoTokenizer.from_pretrained(MODEL)
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt")["input_ids"][:, :16384]
    print(f"\n2. {'weights':<34}{'perplexity':>10}")
    print(f"   {'float32':<34}{perplexity(model, ids):>10.2f}")
    for name, levels in (("int4, blocks of 64", INT4), ("NF4, blocks of 64", NF4)):
        print(f"   {name:<34}{perplexity(quantized_model(levels), ids):>10.2f}")

    # 3. Storage: a float32 scale per block costs 32 / 64 = 0.5 bits per weight; double quantization
    #    stores the scales themselves in 8 bits, with one float32 scale per 256 of them.
    for name, bits in (("float16", 16), ("NF4, float32 scales", 4 + 32 / BLOCK),
                       ("NF4, double quantization", 4 + 8 / BLOCK + 32 / (BLOCK * 256))):
        print(f"3. {name:<26} {bits:6.3f} bits per weight; 7B weights in {7e9 * bits / 8 / 2**30:5.2f} GiB")

    # 4. QLoRA simulated: a LoRA adapter trained on top of NF4 weights (stored here as float32 after
    #    rounding, so this reproduces QLoRA's arithmetic, not its memory savings).
    torch.set_grad_enabled(True)
    examples = [messages(r["text"], LABELS[label_of(r)]) for r in train_split(300)]
    with torch.no_grad():
        before = accuracy_on_test(quantized_model(NF4), tok)
        lora = accuracy_on_test(PeftModel.from_pretrained(quantized_model(None), "adapters/trec-300"), tok)
    trainer, seconds = train_lora(examples, "trec-300-nf4", model=quantized_model(NF4).train())
    print(f"\n4. LoRA on NF4 weights, 300 examples: {seconds / 60:.1f} min")
    report("NF4 base, no adapter", before)
    report("float32 base + LoRA", lora)
    report("NF4 base + LoRA (QLoRA)", accuracy_on_test(trainer.model, tok), lora)
```

Output from our run:

```text
1. NF4 levels: [-1.0, -0.696, -0.525, -0.395, -0.284, -0.185, -0.091, 0.0]
               [0.08, 0.161, 0.246, 0.338, 0.441, 0.563, 0.723, 1.0]
   int4  blocks of 64: mean relative error over all projections 0.1178
   NF4   blocks of 64: mean relative error over all projections 0.0952

2. weights                           perplexity
   float32                                17.59
   int4, blocks of 64                     22.12
   NF4, blocks of 64                      19.47
3. float16                    16.000 bits per weight; 7B weights in 13.04 GiB
3. NF4, float32 scales         4.500 bits per weight; 7B weights in  3.67 GiB
3. NF4, double quantization    4.127 bits per weight; 7B weights in  3.36 GiB

4. LoRA on NF4 weights, 300 examples: 23.6 min
NF4 base, no adapter        0.542 (0.498-0.585)
float32 base + LoRA         0.948 (0.925-0.964)
NF4 base + LoRA (QLoRA)     0.954 (0.932-0.969)   fixed   8, broke   5, McNemar p = 0.58
```

What the output shows:

- **NF4's levels crowd near zero.** Neighboring levels are 0.08 to 0.09 apart around zero and about 0.3
  apart at the ends, where few weights fall. With an exact zero among 16 levels, the set cannot be
  symmetric: NF4 has 7 negative levels and 8 positive ones.
- **Same bits, less error.** With blocks of 64, NF4's mean relative error over all projections is 0.095,
  against 0.118 for int4, about a fifth less.
- **Less error, a much better model.** WikiText-2 perplexity rose from 17.59 to 22.12 with int4, by 4.5,
  and to 19.47 with NF4, by 1.9: less than half the damage for the same storage.
- **The scales are a real cost.** One float32 scale per 64 weights makes 4.5 bits per weight; double
  quantization brings it to 4.127. A 7B model's weights shrink from 13.04 GiB in 16 bits to 3.67 and 3.36
  GiB.
- **The adapter does not mind a rounded base.** The NF4 base alone scores 0.542 on TREC, against 0.560 in
  float32. With the same LoRA training on top (300 examples), the NF4 base reached 0.954 and the float32
  base 0.948: 8 questions fixed, 5 broken, p = 0.58, no measurable difference. This is the QLoRA paper's
  finding in miniature. The run took 23.6 minutes, about the same as the float32 run of §8.10 (22.8),
  because the simulation stores the rounded weights in float32. It shows the effect on quality only.

### QLoRA on a GPU

On an NVIDIA GPU, the real thing takes a few lines. The bitsandbytes library stores the 4-bit weights and
runs the dequantizing matrix multiplications. This code needs a CUDA GPU (a free Colab T4 is enough for a
model of 1 to 3 billion parameters) and was not run for this book:

```python
import torch
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

quant = BitsAndBytesConfig(load_in_4bit=True,
                           bnb_4bit_quant_type="nf4",            # the default is "fp4": ask for NF4
                           bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16)  # dequantize to bf16 for each matmul
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", quantization_config=quant,
                                             device_map="auto")
model = prepare_model_for_kbit_training(model)     # float32 norms, frozen base, checkpointing on
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
# ...then SFTTrainer(model=model, peft_config=lora, ...) exactly as in §8.10
```

Notes on the configuration:

- **`bnb_4bit_quant_type="nf4"` must be explicit.** The configuration's default is the FP4 data type,
  which the QLoRA paper found worse than NF4.
- **`bnb_4bit_compute_dtype=torch.bfloat16`** decides the precision of the matrix multiplications. Its
  default, float32, is slower and gains nothing.
- **`prepare_model_for_kbit_training`** casts the layer norms to float32 for stability, freezes the base
  weights, and turns on activation checkpointing by default, with the input gradients it needs.

QLoRA trades speed for memory. Dequantizing every weight block on every forward and backward pass makes
each step slower than 16-bit LoRA, so use it when 16-bit LoRA does not fit on the GPU you have, not by
default.

> [!WARNING]
> **Common mistakes**
> - **Leaving the quantization type at its default.** You get FP4, not NF4.
> - **Serving the QLoRA adapter on a 16-bit base without checking.** The adapter learned to correct a
>   4-bit model; on the 16-bit model, its corrections are slightly off. Evaluate the combination you
>   serve.
> - **Merging into the 4-bit weights.** Load the base in 16-bit, merge, then quantize the merged model for
>   serving (§8.14).

> **Key takeaways**
> - At 4 bits with blocks of 64, NF4's error was about a fifth lower than int4's, and its perplexity
>   damage less than half (+1.9 against +4.5).
> - The scales cost bits: 4.5 bits per weight with float32 scales, 4.127 with double quantization (a 7B
>   model in 3.36 GiB).
> - LoRA on an NF4 base matched LoRA on a float32 base: 0.954 against 0.948 (p = 0.58).
> - On a GPU, set `bnb_4bit_quant_type="nf4"` explicitly. QLoRA is slower per step than 16-bit LoRA, so
>   use it when memory requires it.

---

## 8.8 Preparing the Dataset

> **In plain words.** A fine-tune copies its data, mistakes included, so the data work matters more than
> the training settings. Before every run, check for duplicates and conflicting labels, test examples
> hiding in the training set, lengths after the chat template, and the balance of the classes.

A fine-tune learns whatever its data contains, including the mistakes. Zhou et al. (2023) fine-tuned a
65B model on 1,000 carefully curated examples (LIMA) and found it competitive with models tuned on far
larger, noisier sets. They concluded that most of a model's knowledge comes from pretraining, and that
fine-tuning mainly teaches format and style. Whatever the size of your set, quality and coverage matter
more than volume. The dataset work is also where most of a fine-tuning project's time should go.

### What a good training set has

- **The production distribution.** Inputs like the ones the model will see: same channels, lengths,
  languages, typos and edge cases. Sample from real traffic (with consent and privacy review) wherever
  possible.
- **Correct, consistent targets.** One way to answer each kind of input. Inconsistent labels or styles
  teach the model to be inconsistent. Write a labelling guide, measure agreement between labellers, and
  resolve disagreements before training.
- **Coverage of the hard cases.** Ambiguous inputs, refusals, "I don't know" cases and rare categories, in
  proportions that teach the behavior you want rather than only the frequencies of the raw traffic.
- **A frozen, separate test set.** Split by the unit that leaks (user, document, time), as §7.12
  described, and never train or tune on it.

### Checks before every training run

The listing runs the checks that catch the common problems on the TREC training set:

1. exact duplicates, and duplicates with conflicting labels;
2. test questions that also appear in training, exactly or nearly;
3. token lengths with the chat template, and the class balance of each split;
4. what happens to a newly added special token.

```python
"""data_prep.py — checks before fine-tuning: duplicates, leaks, conflicts, lengths, balance, new tokens."""
import re
from collections import Counter, defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from trec import LABELS, MODEL, data, label_of, messages

train, test = list(data["train"]), list(data["test"])


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def shingles(text: str, n: int = 5) -> set[str]:
    t = norm(text)
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


# 1. Exact duplicates and label conflicts inside the training set.
by_text = defaultdict(list)
for r in train:
    by_text[norm(r["text"])].append(LABELS[label_of(r)])
dupes = {t: ls for t, ls in by_text.items() if len(ls) > 1}
conflicts = {t: ls for t, ls in dupes.items() if len(set(ls)) > 1}
print(f"1. {len(train)} training questions, {len(by_text)} distinct after normalization; "
      f"{len(dupes)} repeated, {len(conflicts)} with conflicting labels")
for t, ls in list(conflicts.items())[:3]:
    print(f"   {t!r}: {ls}")

# 2. Leaks: test questions that also appear in training, exactly or nearly (character 5-gram Jaccard).
train_sh = [(shingles(r["text"]), r) for r in train]
exact = [r for r in test if norm(r["text"]) in by_text]
near = []
for r in test:
    s = shingles(r["text"])
    best = max(train_sh, key=lambda pair: len(s & pair[0]) / len(s | pair[0]))
    score = len(s & best[0]) / len(s | best[0])
    if score >= 0.8 and norm(r["text"]) not in by_text:
        near.append((score, r["text"], best[1]["text"]))
print(f"2. {len(test)} test questions: {len(exact)} also in training verbatim, {len(near)} more with "
      f"Jaccard >= 0.8")
for score, a, b in sorted(near, reverse=True)[:3]:
    print(f"   {score:.2f}  test: {a!r}\n         train: {b!r}")

# 3. Lengths in tokens, as the model sees them (chat template included), and class balance.
tok = AutoTokenizer.from_pretrained(MODEL)
def n_tokens(msgs: list[dict]) -> int:
    return len(tok.apply_chat_template(msgs, tokenize=True, return_dict=False))  # a list, not a dict


lengths = torch.tensor([n_tokens(messages(r["text"], LABELS[label_of(r)])) for r in train],
                       dtype=torch.float)
overhead = n_tokens(messages(""))                       # system prompt and template, no question
print(f"3. tokens per example: min {lengths.min():.0f}, median {lengths.median():.0f}, "
      f"max {lengths.max():.0f}; {overhead} of them are the system prompt and the template")
for name, rows in (("train", train), ("test", test)):
    counts = Counter(LABELS[label_of(r)] for r in rows)
    print(f"   {name:<5} " + "  ".join(f"{label} {counts[label] / len(rows):.1%}" for label in LABELS))

# 4. A new special token starts untrained: whatever its embedding row holds is a guess.
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
rows = model.get_input_embeddings().weight.shape[0]
tok.add_special_tokens({"additional_special_tokens": ["<|qtype|>"]})
new_id = tok.convert_tokens_to_ids("<|qtype|>")
if new_id >= rows:
    model.resize_token_embeddings(len(tok))           # adds rows, initialized to the mean of the old ones
emb = model.get_input_embeddings().weight
norms = emb[:new_id].norm(dim=1)
print(f"4. '<|qtype|>' is id {new_id}; the embedding matrix has {rows} rows, so it "
      f"{'needed a new row' if new_id >= rows else 'reuses an unused padding row'}")
print(f"   its row's norm {emb[new_id].norm():.3f}, against a median of {norms.median():.3f} for the "
      f"existing tokens")
print(f"   input and output embeddings shared: {model.get_output_embeddings().weight is emb}")
```

Output from our run:

```text
1. 5452 training questions, 5378 distinct after normalization; 66 repeated, 0 with conflicting labels
2. 500 test questions: 11 also in training verbatim, 1 more with Jaccard >= 0.8
   0.80  test: 'Who was the 23rd president of the United States ?'
         train: 'Who was the 3rd president of the United States ?'
3. tokens per example: min 49, median 57, max 99; 40 of them are the system prompt and the template
   train abbreviation 1.6%  description 21.3%  entity 22.9%  human 22.4%  location 15.3%  number 16.4%
   test  abbreviation 1.8%  description 27.6%  entity 18.8%  human 13.0%  location 16.2%  number 22.6%
4. '<|qtype|>' is id 151665; the embedding matrix has 151936 rows, so it reuses an unused padding row
   its row's norm 0.296, against a median of 0.451 for the existing tokens
   input and output embeddings shared: True
```

What the output shows:

- **Duplicates, but no conflicts.** The 5,452 training questions reduce to 5,378 distinct ones after
  normalization; 66 questions appear more than once, always with the same label. Agreeing duplicates only
  give a few questions extra weight. Conflicting ones would teach the model to guess, and would have to be
  resolved by hand.
- **The standard split leaks.** 11 of the 500 test questions (2.2%) also appear, word for word, in the
  training set. A model that memorizes its training data gets those right for free, which could add up to
  2.2 points to a score. We keep the standard split so that our numbers stay comparable with Chapter 4's
  and with published results. On your own data, remove such leaks before training. The one near-duplicate
  flagged at Jaccard 0.80 is a different question ("23rd president" against "3rd president"): similarity
  finds candidates, and a person decides.
- **Short examples, mostly template.** An example is 49 to 99 tokens long (median 57), and 40 of those
  tokens are the system prompt and the chat template (Chapter 4 counted 35 for the system turn; the empty
  user turn adds 5). The `max_length=256` of §8.10 truncates nothing. Most of every example is prompt,
  which is why the loss mask of §8.3 trains only 5.3% of the tokens.
- **The test set is not distributed like the training set.** Human questions (the answer is a person or a
  group) are 22.4% of the training set but 13.0% of the test set, and description and number questions are
  more common in the test set. Overall accuracy weights the classes by the test mix, so look at per-class
  results as well, especially for rare classes: abbreviation is 1.6% of the training set and 9 test
  questions.
- **A new special token gets a row that no token used.** Qwen2.5's embedding matrix has 151,936 rows, more
  than the tokenizer's 151,665 tokens, so `<|qtype|>` took one of the 271 spare rows and no resize was
  needed. No token mapped to that row during pretraining, so it was never read as an input. Its norm,
  0.296 against a median of 0.451, shows it is unlike the learned rows. Input and output embeddings are
  shared in this model, so the same row also decides how readily the model writes the token. Train the row
  (see the warning below), or express the new field with existing tokens.

### Formats and templates

Store training data as conversations in the `messages` format, one JSON object per line (JSONL) or as
Parquet. Keep source, version and labeller as extra columns (§7.12). Render the conversations with the
model's own chat template, through the same function at training and at serving time (§8.3). For a
multi-turn assistant, include multi-turn examples; a model fine-tuned only on single turns forgets how to
use the conversation. For a tool-using assistant, include the tool calls and tool results in the
template's format.

> [!WARNING]
> **Common mistakes**
> - **Test examples in the training set.** Deduplicate across splits, exactly and nearly, before every
>   run. A leak inflates the test score of exactly the model you most want to evaluate honestly.
> - **Training on raw, unreviewed outputs of another model.** Mistakes in the data become mistakes in the
>   model, delivered with more confidence (§8.9).
> - **Adding special tokens without training their embeddings.** A new token's embedding is untrained.
>   Train the embedding and output rows (`modules_to_save`, or PEFT's `trainable_token_indices` for just
>   the new rows), or reuse existing tokens.
> - **One long example per conversation, cut at the maximum length.** Check the length distribution, and
>   raise the limit or split the conversation at turn boundaries.

> **Key takeaways**
> - Quality and coverage beat volume: LIMA tuned a 65B model on 1,000 curated examples.
> - TREC's standard split leaks: 11 of the 500 test questions appear word for word in the training set
>   (2.2%).
> - An example is 49 to 99 tokens long, 40 of them template: nothing is truncated at 256, and most of each
>   example is prompt.
> - A new special token landed on a spare embedding row that no token had used (norm 0.296 against a
>   median of 0.451). Train new token rows, or use existing tokens.

---

## 8.9 Synthetic Data and Distillation

> **In plain words.** Distillation lets a large model teach a small one: the teacher labels or writes the
> training data, and a cheaper student learns from it. The safest version labels real inputs, so that only
> the labels are synthetic. A student rarely ends up much better than the labels it learned from.

Labelled data is the scarce input of fine-tuning, and a strong model can produce it. That is
**distillation**: a large **teacher** model generates the training data, and a smaller **student** learns
from it, so that the student does the teacher's job at a fraction of the cost. Most synthetic-data
pipelines are a form of it:

| Pattern | The teacher produces | Example |
|---|---|---|
| Labelling | Labels or answers for real, unlabelled inputs | Classify a month of support tickets, train a small classifier on them |
| Generating inputs | New inputs, then answers for them | Self-Instruct (Wang et al., 2023) bootstrapped instructions from 175 seed tasks |
| Rationales | Explanations or reasoning along with the answers | Distilling step-by-step (Hsieh et al., 2023): small models trained on rationales beat larger ones with less data |
| Preferences | Judgments between two replies | AI feedback for DPO (§8.11), as in Constitutional AI (Bai et al., 2022) |
| Rewriting | Paraphrases, translations, harder variants of existing examples | Augmenting rare classes |

Labelling real inputs is the safest pattern, because the inputs come from the true distribution and only
the labels are synthetic. Generated inputs drift toward what the teacher finds typical: less varied, and
missing the strange cases that real traffic contains. Training models repeatedly on model output narrows
the distribution further. Shumailov et al. (2024) showed that the tails disappear first ("model
collapse").

### A teacher and a student

The listing distills on a small scale. The teacher is Qwen2.5-0.5B with Chapter 4's best prompt, label
definitions and six examples, which scored 65.6% on the TREC test set. It labels the 5,452 training
questions as if they had no labels. The student is a logistic regression on `all-MiniLM-L6-v2` sentence
embeddings (Chapter 5), a feature-extraction model in the sense of §8.2. The listing compares students
trained on the teacher's labels, on only its most confident labels, on 60 hand labels, and on all the
gold labels, which is the ceiling for this student.

```python
"""distill.py — LLM-labelled data distilled into a small classifier: a 0.5B teacher, a 22M student."""
import time

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from eval_stats import mcnemar, wilson_interval
from trec_prompts import DEFINITIONS, INSTRUCTION, classify, data, few_shot_turns, label_of   # Chapter 4

train_q, test_q = data["train"]["text"], data["test"]["text"]
gold_train = np.array([label_of(r) for r in data["train"]])
gold_test = np.array([label_of(r) for r in data["test"]])


def report(name: str, correct: np.ndarray, reference: np.ndarray | None = None) -> None:
    lo, hi = wilson_interval(int(correct.sum()), len(correct))
    line = f"{name:<50}{correct.mean():.3f} ({lo:.3f}-{hi:.3f})"
    if reference is not None:
        worse, better, p = mcnemar(reference.astype(int), correct.astype(int))
        line += f"   vs teacher: +{better} -{worse}, p = {p:.2g}"
    print(line, flush=True)


# 1. The teacher labels the 5,452 training questions as if they were unlabelled, with Chapter 4's best
#    prompt: definitions plus six examples (65.6% on the test set in §4.3).
system, shots = INSTRUCTION + DEFINITIONS, few_shot_turns(1, 1)
teacher_train = classify(system, shots, train_q)[0].exp().numpy()
start = time.perf_counter()                               # timed on the 500 test questions, like the student
teacher_test = classify(system, shots, test_q)[0].argmax(-1).numpy() == gold_test
teacher_ms = (time.perf_counter() - start) / len(test_q) * 1000
labels, confidence = teacher_train.argmax(1), teacher_train.max(1)
confident = confidence >= np.median(confidence)
agree = labels == gold_train
print(f"1. teacher: {teacher_ms:.0f} ms per question, one at a time with its prompt prefix cached;\n"
      f"   its labels agree with the gold training labels on "
      f"{agree.mean():.1%} of all questions, {agree[confident].mean():.1%} of the more confident half")

# 2. The student: logistic regression on all-MiniLM-L6-v2 sentence embeddings (Chapter 5).
encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
x_train = encoder.encode(train_q, batch_size=64, normalize_embeddings=True)
start = time.perf_counter()
x_test = encoder.encode(test_q, batch_size=64, normalize_embeddings=True)
student_ms = (time.perf_counter() - start) / len(test_q) * 1000


def student(rows: np.ndarray, targets: np.ndarray) -> np.ndarray:
    classifier = LogisticRegression(max_iter=2000).fit(x_train[rows], targets[rows])
    return classifier.predict(x_test) == gold_test


everything = np.ones(len(train_q), dtype=bool)
sixty = np.zeros(len(train_q), dtype=bool)
sixty[np.random.default_rng(0).choice(len(train_q), 60, replace=False)] = True
print(f"2. student: {student_ms:.1f} ms per question to embed, 64 at a time; accuracy on the 500 test "
      "questions:")
report("   teacher (Qwen2.5-0.5B, 6 shots + definitions)", teacher_test)
report("   student, 5,452 teacher labels", student(everything, labels), teacher_test)
report(f"   student, {confident.sum():,} most confident teacher labels", student(confident, labels),
       teacher_test)
report("   student, 60 gold labels", student(sixty, gold_train), teacher_test)
report("   student, 5,452 gold labels (the ceiling)", student(everything, gold_train), teacher_test)
```

Output from our run:

```text
1. teacher: 480 ms per question, one at a time with its prompt prefix cached;
   its labels agree with the gold training labels on 59.6% of all questions, 74.7% of the more confident half
2. student: 2.0 ms per question to embed, 64 at a time; accuracy on the 500 test questions:
   teacher (Qwen2.5-0.5B, 6 shots + definitions)  0.656 (0.613-0.696)
   student, 5,452 teacher labels                  0.620 (0.577-0.661)   vs teacher: +40 -58, p = 0.086
   student, 2,726 most confident teacher labels   0.626 (0.583-0.667)   vs teacher: +42 -57, p = 0.16
   student, 60 gold labels                        0.444 (0.401-0.488)   vs teacher: +58 -164, p = 1.8e-12
   student, 5,452 gold labels (the ceiling)       0.914 (0.886-0.936)   vs teacher: +149 -20, p = 7.1e-23
```

What the output shows:

- **The student came close to its teacher, not past it.** Trained on the teacher's 5,452 labels, the
  student scored 0.620 against the teacher's 0.656. It fixed 40 of the teacher's errors and made 58 new
  ones, and with p = 0.086 the gap is not significant on 500 questions. It reached that from labels of
  which only 59.6% matched the gold ones. A student copies its teacher's mistakes along with its answers,
  so the teacher's accuracy is the level to expect, not the level to beat.
- **Filtering cleaned the labels but did not help the student.** The more confident half of the teacher's
  labels matched the gold labels 74.7% of the time, against 59.6% for all of them. A student trained on
  that half scored 0.626, only 0.6 points above the one trained on everything, and the difference is
  within the noise. Filtering threw away half the examples, and the ones it dropped are the questions the
  teacher found hard, probably the ones the student most needed to see.
- **Many noisy labels beat a few clean ones.** The same student trained on 60 gold labels scored 0.444,
  17.6 points below the student trained on the teacher's labels. Sixty random questions held only 2
  abbreviation questions and 4 numeric ones. In §8.10, 60 examples were enough for LoRA because the
  language model already did the task from its instruction alone (0.560). A logistic regression on
  embeddings knows nothing about the task and learns every class from its examples.
- **The labels, not the student, set the limit.** With all 5,452 gold labels the same student scored
  0.914, far above the teacher's best prompt. A 22-million-parameter encoder with a linear classifier can
  do this task well. What held it at 0.620 was the quality of its labels, so a better teacher, or a review
  of the labels the teacher was unsure about, is what would move it toward 0.914.
- **The student is far cheaper to run.** It embeds a question in 2.0 ms, against the teacher's 480 ms. The
  comparison is not like for like: the student ran 64 questions at a time, the teacher one at a time with
  its shared 337-token prompt computed once and reused. Batching would speed the teacher up too, but a
  22-million-parameter encoder reading one short question does far less work than a 494-million-parameter
  decoder reading the question after 337 tokens of instructions and examples. The listing ran for about an
  hour on a laptop CPU, almost all of it the teacher labelling the 5,452 training questions.

The same recipe produces the trained query router of §6.20. An LLM router labels a sample of logged
queries with their routes, a small classifier is trained on their embeddings, and the classifier
handles the traffic. Only the queries it is unsure about still go to the LLM router.

### Making synthetic data trustworthy

- **Use the strongest teacher you are allowed to.** A student rarely ends up much better than its labels.
  With a hosted model as teacher, use structured output so that every label parses (§4.5), and its batch
  API to halve the cost (§11.17).
- **Filter.** Keep labels the teacher is confident in, or that two prompts or two teachers agree on. For
  verifiable outputs, such as code, SQL or arithmetic, keep only those that pass the check.
- **Review a sample by hand,** and measure the teacher against a small gold set before labelling thousands
  of inputs.
- **Deduplicate and check diversity,** especially for generated inputs: near-duplicate generations teach
  one example many times.
- **Keep evaluation data out.** A teacher that has seen the benchmark can leak it into the training set
  (§12.3).
- **Read the terms.** Several providers' terms restrict using their models' outputs to train competing
  models. Check what your agreement allows before you distill from an API.

> [!IMPORTANT]
> **Interview focus:** distillation questions usually come as cost questions: "This classifier calls a
> frontier model 2 million times a day. How would you make it cheaper?" A good answer labels real traffic
> with the large model, trains and evaluates a small model on those labels against a gold set, and routes
> uncertain inputs back to the large model (§11.17).

> **Key takeaways**
> - The teacher (Qwen2.5-0.5B with Chapter 4's best prompt, 0.656 on the test set) labelled the 5,452
>   training questions; 59.6% of its labels matched the gold ones.
> - The student scored 0.620 on all of the teacher's labels, 0.626 on the more confident half, 0.444 with
>   60 gold labels, and 0.914 with all the gold labels.
> - The student's limit was its teacher, not its own capacity: better labels would raise it toward 0.914.
> - The student embeds a question in 2.0 ms against the teacher's 480 ms (batched against one at a time):
>   distillation is a decision about serving cost.
> - Filter the labels, check the teacher on a gold sample, keep evaluation data out, and read the
>   provider's terms.

---

## 8.10 Training Pipelines with Hugging Face TRL

> **In plain words.** Four libraries make up the open-source fine-tuning stack: Transformers (models and
> the training loop), PEFT (adapters), TRL (one trainer per method) and Accelerate (one device or many).
> This section uses them to fine-tune the chapter's model on TREC and compares the result with Chapter 4's
> prompts on the same 500 questions.

Four libraries make up the standard open-source fine-tuning stack:

- **Transformers** supplies the models and the generic `Trainer` loop: batching, gradient accumulation,
  mixed precision, checkpoints, logging.
- **PEFT** wraps a model with LoRA or another adapter, and saves, loads, merges and combines adapters.
- **TRL** (Transformer Reinforcement Learning) adds a trainer per post-training method: `SFTTrainer`,
  `DPOTrainer`, `GRPOTrainer`, `RewardTrainer`, `KTOTrainer` and others. Each knows its data formats,
  templates and loss.
- **Accelerate** runs the same script on one CPU, one GPU or many GPUs with DDP, FSDP or DeepSpeed (§8.4).

### The experiment: prompting against fine-tuning

Chapter 4 engineered prompts for TREC question types with Qwen2.5-0.5B and measured them on all 500 test
questions: 56.0% zero-shot, 65.6% with label definitions and six examples (§4.3). The listing fine-tunes
the same model on 60, 300 and 1,500 training questions and evaluates it the same way. It uses the
zero-shot prompt, the same label scoring (§3.5) and the same test questions, so that every number is
directly comparable with Chapter 4's. The training function is reused by later listings.

```python
"""trec.py — Chapter 4's TREC question types as fine-tuning data, and a batched label-scoring evaluator."""
import random

import torch
from datasets import load_dataset

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
CODES = {"ABBR": "abbreviation", "DESC": "description", "ENTY": "entity", "HUM": "human", "LOC": "location",
         "NUM": "number"}                                  # TREC coarse classes, as in Chapter 4
LABELS = list(CODES.values())
INSTRUCTION = ("Classify the question by the type of answer it expects. Reply with exactly one word: "
               "abbreviation, description, entity, human, location or number.")

data = load_dataset("SetFit/TREC-QC")


def label_of(row: dict) -> int:
    return LABELS.index(CODES[row["label_coarse_original"]])   # by code: the integer ids are not in order


def messages(question: str, label: str | None = None, system: str | None = INSTRUCTION) -> list[dict]:
    """One example in chat format; with a label, the assistant turn that fine-tuning learns."""
    turns = [{"role": "system", "content": system}] if system else []
    turns += [{"role": "user", "content": question}]
    return turns + ([{"role": "assistant", "content": label}] if label else [])


def train_split(n: int | None = None, seed: int = 0) -> list[dict]:
    """A shuffled slice of the 5,452 training questions (the same order for every listing)."""
    rows = list(data["train"])
    random.Random(seed).shuffle(rows)
    return rows[:n]


TEST_QUESTIONS = data["test"]["text"]
TEST_GOLD = torch.tensor([label_of(r) for r in data["test"]])


@torch.no_grad()
def label_scores(model, tok, questions: list[str], system: str | None = INSTRUCTION,
                 labels: list[str] = LABELS, batch_size: int = 16) -> torch.Tensor:
    """Log-probabilities of the labels' first tokens at the start of the reply (Chapter 4's scoring)."""
    label_ids = [tok(label, add_special_tokens=False)["input_ids"][0] for label in labels]
    assert len(set(label_ids)) == len(labels)       # each label must start with its own token
    tok.padding_side = "left"                       # every prompt ends where the reply starts
    model.eval()
    out = []
    for i in range(0, len(questions), batch_size):
        prompts = [tok.apply_chat_template(messages(q, system=system), add_generation_prompt=True,
                                           tokenize=False) for q in questions[i:i + batch_size]]
        batch = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        positions = (batch["attention_mask"].cumsum(-1) - 1).clamp(min=0)    # positions ignore padding
        logits = model(**batch, position_ids=positions, logits_to_keep=1).logits[:, -1]
        out.append(logits[:, label_ids].float().log_softmax(-1))
    return torch.cat(out)


def accuracy_on_test(model, tok, system: str | None = INSTRUCTION) -> torch.Tensor:
    """A boolean per test question: is the highest-scoring label the gold one?"""
    return label_scores(model, tok, TEST_QUESTIONS, system=system).argmax(-1) == TEST_GOLD
```

```python
"""sft_lora.py — LoRA fine-tuning of Qwen2.5-0.5B on TREC question types with TRL: a learning curve."""
import json
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from eval_stats import mcnemar, wilson_interval
from trec import LABELS, MODEL, accuracy_on_test, label_of, messages, train_split

tok = AutoTokenizer.from_pretrained(MODEL)


def train_lora(examples: list[list[dict]], name: str, epochs: int = 3, model=None, **overrides):
    """Fine-tune a LoRA adapter on chat examples (on the base model unless `model` is given);
    returns the trainer and the training time in seconds."""
    settings = dict(
        output_dir=f"runs/{name}", num_train_epochs=epochs, per_device_train_batch_size=8,
        learning_rate=2e-4,               # TRL's SFT default (2e-5) suits full fine-tuning; LoRA needs more
        lr_scheduler_type="cosine", warmup_steps=0.05, weight_decay=0.0,
        assistant_only_loss=True,         # learn the reply, not the system prompt and the question
        max_length=256, bf16=False,       # float32: TRL's bf16 default is meant for GPUs
        activation_checkpointing=False,   # TRL's default trades ~20% speed for memory we do not need here
        logging_steps=0.25, save_strategy="no", report_to="none", seed=0)
    settings.update(overrides)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
                      task_type="CAUSAL_LM")
    model = model or AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    trainer = SFTTrainer(model=model, args=SFTConfig(**settings), processing_class=tok, peft_config=lora,
                         train_dataset=Dataset.from_list([{"messages": m} for m in examples]))
    start = time.perf_counter()
    trainer.train()
    return trainer, time.perf_counter() - start


def report(name: str, correct: torch.Tensor, reference: torch.Tensor | None = None) -> None:
    lo, hi = wilson_interval(int(correct.sum()), len(correct))
    line = f"{name:<28}{correct.float().mean():.3f} ({lo:.3f}-{hi:.3f})"
    if reference is not None:
        broke, fixed, p = mcnemar(reference.int().tolist(), correct.int().tolist())
        line += f"   fixed {fixed:3d}, broke {broke:3d}, McNemar p = {p:.2g}"
    print(line, flush=True)


if __name__ == "__main__":
    sizes = [int(n) for n in sys.argv[1:]] or [60, 300, 1500]
    zero_shot = accuracy_on_test(AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32), tok)
    print(f"{'model':<28}{'accuracy (95% CI)':<20}   vs zero-shot, on all 500 test questions")
    report("zero-shot (Chapter 4)", zero_shot)
    for n in sizes:
        rows = train_split(n)
        trainer, seconds = train_lora([messages(r["text"], LABELS[label_of(r)]) for r in rows], f"trec-{n}")
        state = trainer.state
        trainable, total = trainer.model.get_nb_trainable_parameters()
        print(f"\n{n} examples, 3 epochs: {state.global_step} steps in {seconds / 60:.1f} min "
              f"({seconds / state.global_step:.1f} s/step); {trainable / 1e6:.2f} M of {total / 1e6:.0f} M "
              f"parameters trained")
        print("training loss by quarter:", [round(h["loss"], 3) for h in state.log_history if "loss" in h])
        correct = accuracy_on_test(trainer.model, tok)
        report(f"LoRA, {n} examples", correct, zero_shot)
        out = Path(f"adapters/trec-{n}")
        trainer.model.save_pretrained(out)                     # the adapter only, tens of MB
        (out / "training_args.json").write_text(trainer.args.to_json_string())   # every setting, for §8.16
        (out / "eval.json").write_text(json.dumps({"test_set": "TREC test, 500 questions",
                                                   "accuracy": round(correct.float().mean().item(), 4)}))
```

Notes on the listing:

- **Every TRL default that does not fit is overridden explicitly.** The SFT learning rate default (2e-5)
  is a full fine-tuning value. bf16 mixed precision is on by default, and on most CPUs bf16 arithmetic is
  slow (Chapter 5 measured a 6.2-fold slowdown). Activation checkpointing is also on by default, trading
  about 20% speed for memory that a 0.5B model on a 16 GB machine does not need.
- **`assistant_only_loss=True`** trains on the label and the end-of-turn token only (§8.3).
- **The evaluation does not generate.** Label scoring reads the probabilities of the six label words at
  the start of the reply, exactly as Chapter 4 did, so that formatting cannot cause errors and the
  comparison with prompting is fair. `label_scores` batches with left padding and passes explicit position
  ids, so that padding does not shift the positions of real tokens.
- **The adapters are saved** for §8.12–8.14. Each is a directory with `adapter_config.json` (the base
  model's name, the rank, the target modules) and `adapter_model.safetensors`.

Output from our run:

```text
model                       accuracy (95% CI)      vs zero-shot, on all 500 test questions
zero-shot (Chapter 4)       0.560 (0.516-0.603)

60 examples, 3 epochs: 24 steps in 3.8 min (9.5 s/step); 8.80 M of 503 M parameters trained
training loss by quarter: [0.902, 0.405, 0.202, 0.114]
LoRA, 60 examples           0.852 (0.818-0.880)   fixed 160, broke  14, McNemar p = 4.2e-28

300 examples, 3 epochs: 114 steps in 22.8 min (12.0 s/step); 8.80 M of 503 M parameters trained
training loss by quarter: [0.399, 0.093, 0.084]
LoRA, 300 examples          0.948 (0.925-0.964)   fixed 197, broke   3, McNemar p = 2.1e-42

1500 examples, 3 epochs: 564 steps in 100.6 min (10.7 s/step); 8.80 M of 503 M parameters trained
training loss by quarter: [0.203, 0.087, 0.037, 0.005]
LoRA, 1500 examples         0.974 (0.956-0.985)   fixed 210, broke   3, McNemar p = 3.1e-45
```

What the output shows:

- **Sixty examples beat the best prompt.** Trained on 60 questions, the adapter scored 0.852, against
  0.656 for Chapter 4's best prompt (definitions and six examples) and 0.560 zero-shot. It fixed 160 of
  the zero-shot model's errors and broke 14 of its correct answers, and the confidence intervals do not
  overlap. It uses the 35-token zero-shot instruction, not the 337-token prompt.
- **The curve flattens.** Five times more data, from 60 to 300 examples, gained 9.6 points. Five times
  more again, from 300 to 1,500, gained 2.6. With 1,500 examples, the adapter answers 487 of the 500 test
  questions correctly. For this task, a few hundred good examples get most of the way, and more data buys
  the last few points.
- **On a laptop CPU, training takes minutes to under two hours.** The three runs took 3.8, 22.8 and 100.6
  minutes, about 10 seconds per step of 8 examples. Each trained 8.8 million of 503 million parameters
  (the total includes the adapter's own 8.8 million).
- **The training loss says little about the test.** In the last quarter of the 1,500-example run, the loss
  fell to 0.005: the model nearly memorized its training labels. Only the held-out accuracy shows that it
  also generalized. Even the best adapter broke 3 questions that zero-shot answered correctly. Look at the
  flips, not only the totals (§8.12).

### From a script to a pipeline

A fine-tune that matters runs more than once: new data arrives, the base model is updated, a bug in the
labels is fixed. Treat it as a pipeline whose every run is reproducible and recorded:

- **Configuration in files.** `SFTConfig` and `LoraConfig` values in a YAML file under version control.
  TRL's command line (`trl sft --config sft.yaml`) and tools such as Axolotl are built around such files.
- **Data with a version.** The training and evaluation sets as files with a content hash, produced by a
  script from raw sources, never edited by hand (§7.12).
- **Validation during training.** `eval_strategy="steps"` with a validation split shows overfitting as it
  happens, and `load_best_model_at_end` keeps the best checkpoint rather than the last.
- **Tracking.** `report_to="wandb"`, `"mlflow"` or `"trackio"` records the losses, the configuration and
  the environment of every run.
- **Checkpoints.** `save_strategy="steps"` and `resume_from_checkpoint=True` make a long run survive a
  preempted spot instance.
- **A registry.** Record each adapter with its base model and revision, the data hash, the configuration,
  the evaluation results and the commit of the training code, in a model registry such as MLflow's
  (§12.10).
- **A gate.** Promote a new adapter only if it beats the current one on the evaluation set without
  regressions elsewhere (§8.12, §12.9).

Other tools wrap the same stack:

- **Unsloth** speeds up single-GPU LoRA and QLoRA with hand-written kernels.
- **Axolotl** and **LLaMA-Factory** drive training from configuration files.
- **torchtune** is PyTorch's own fine-tuning library.

Several model providers and cloud platforms also offer hosted fine-tuning of their models. You upload
data and get back a model endpoint, at the price of less control and a model you cannot download. The
data and evaluation work of this chapter is the same in every case.

> [!WARNING]
> **Common mistakes**
> - **Evaluating with a different prompt or decoding than in training.** The fine-tune looks worse or
>   better than it is (§8.12).
> - **Tuning hyperparameters on the test set.** Hold out a validation split for that, and touch the test
>   set once per candidate.
> - **Trusting the training loss.** A falling loss shows the model fits the training data, not that it
>   does the task. Only the held-out evaluation says that.
> - **No baseline.** Always report the prompted model's score next to the fine-tuned one's. Fine-tuning
>   that does not beat a good prompt is not worth serving.

> **Key takeaways**
> - 60 examples gave 0.852, already 20 points above the best prompt (0.656); 300 gave 0.948 and 1,500 gave
>   0.974.
> - The curve flattens: five times more data gained 9.6 points, and five times more again gained 2.6.
> - Training took 3.8, 22.8 and 100.6 minutes on a laptop CPU.
> - Override the TRL defaults meant for GPUs and full fine-tuning: the learning rate, bf16 and activation
>   checkpointing.
> - Treat training as a pipeline: configuration in files, versioned data, validation, tracking, a registry
>   and a release gate.

---

## 8.11 Preference Optimization: DPO and GRPO

> **In plain words.** Some qualities are easier to judge than to demonstrate. DPO learns from pairs of a
> better and a worse reply, making the better one more likely relative to where the model started. GRPO
> learns from a score: it samples several replies to each prompt and reinforces those that scored above
> their group's average, so it can only learn on prompts the model sometimes gets right.

SFT needs a demonstration of the right output for every input. Some qualities are hard to demonstrate and
easy to judge: which of two answers is clearer, safer or better calibrated; whether an answer is correct,
when a program can check it. Preference optimization trains on such judgments. Chapter 3 (§3.7)
introduced its methods and derived the DPO loss. This section runs two of them with TRL:

- **DPO** learns from pairs of a preferred and a rejected reply.
- **GRPO** learns from a reward computed on the model's own samples.

### DPO in practice

Direct Preference Optimization (Rafailov et al., 2023) raises the log-probability of the chosen reply
relative to the rejected one. Both are measured against a frozen **reference model**, usually the starting
point of training:

$$
\mathcal{L}_{\text{DPO}} = -\log \sigma\Big(\beta \Big[\log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\Big]\Big)
$$

The parameter $\beta$ sets how far the model may move from the reference. A small $\beta$ allows larger
changes, and 0.1 is TRL's default. With a LoRA adapter, the reference costs no extra memory: it is the
same
model with the adapter switched off, which `DPOTrainer` does automatically when it gets a `peft_config`.

Where the pairs come from decides what DPO learns:

- **Human judgments** of two replies are the original source, and the most expensive.
- **AI judgments** from a stronger model or a rubric are cheaper; check them against a human sample.
- **On-policy pairs**, sampled from the model being trained and then ranked, tend to work better than
  pairs written by other models (Tajwar et al., 2024). The model learns to move away from its own mistakes
  rather than toward someone else's style.

TRL implements many variants through `loss_type`:

- **IPO** regularizes against overfitting the preferences.
- **KTO** learns from single replies marked good or bad, without pairs (Ethayarajh et al., 2024).
- Others (`DPOTrainer`'s documentation lists them) drop the reference model or change the margin.

Start with the standard sigmoid loss.

The listing uses DPO for a common request: make the model answer briefly without being told to. It builds
on-policy pairs from SmolLM2-135M itself. The chosen reply is what the model says when the system prompt
asks for one short sentence. The rejected reply is what it says by default. The prompts in the pairs do
*not* contain the instruction, so DPO has to move the behavior into the weights. This is a form of
**context distillation**: a behavior that needed a prompt becomes the default.

```python
"""dpo_concise.py — DPO with a LoRA adapter: teach a small model to answer briefly without being asked to."""
import textwrap

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from trec import train_split

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
BRIEF = "Answer in one short sentence."
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)


@torch.no_grad()
def answer(m, questions: list[str], system: str | None = None, max_new_tokens: int = 128):
    """Greedy replies in batches of 16, left-padded, and how many were cut off at max_new_tokens."""
    tok.padding_side, out, cut = "left", [], 0
    prefix = [{"role": "system", "content": system}] if system else []
    for i in range(0, len(questions), 16):
        chats = [prefix + [{"role": "user", "content": q}] for q in questions[i:i + 16]]
        batch = tok(tok.apply_chat_template(chats, add_generation_prompt=True, tokenize=False),
                    return_tensors="pt", padding=True, add_special_tokens=False)
        ids = m.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False)
        new = ids[:, batch["input_ids"].shape[1]:]
        cut += int((new != tok.eos_token_id).all(dim=1).sum())             # never produced the end token
        out += tok.batch_decode(new, skip_special_tokens=True)
    tok.padding_side = "right"
    return [o.strip() for o in out], cut


def summary(name: str, replies: list[str], cut: int) -> None:
    words = [len(r.split()) for r in replies]
    print(f"   {name:<12} {sum(words) / len(words):5.1f} words on average, {cut} of {len(replies)} cut off "
          f"at 128 tokens")


# 1. Preference pairs from the model itself: the reply it gives when asked to be brief (chosen) against the
#    reply it gives by default (rejected). The prompts in the pairs do not contain the instruction.
questions = [r["text"] for r in train_split(400)]
train_q, test_q = questions[:300], questions[300:]
chosen, _ = answer(model, train_q, system=BRIEF, max_new_tokens=48)
rejected, _ = answer(model, train_q)
pairs = [(q, c, r) for q, c, r in zip(train_q, chosen, rejected) if len(c.split()) < len(r.split())]
print(f"1. {len(pairs)} of {len(train_q)} prompts give a pair (brief reply shorter than the default one)")
dataset = Dataset.from_list([{"prompt": [{"role": "user", "content": q}],
                              "chosen": [{"role": "assistant", "content": c}],
                              "rejected": [{"role": "assistant", "content": r}]} for q, c, r in pairs])

# 2. DPO: raise the likelihood of chosen over rejected, relative to the frozen model (the reference).
before, cut_before = answer(model, test_q)
config = DPOConfig(output_dir="runs/dpo", beta=0.1, learning_rate=5e-5, num_train_epochs=2,
                   per_device_train_batch_size=8, max_length=256, bf16=False, activation_checkpointing=False,
                   logging_steps=0.25, save_strategy="no", report_to="none", seed=0)
trainer = DPOTrainer(model=model, args=config, train_dataset=dataset, processing_class=tok,
                     peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear",
                                            task_type="CAUSAL_LM"))   # reference = adapter switched off
trainer.train()
print(f"2. {trainer.state.global_step} steps; by quarter of training:")
for h in (h for h in trainer.state.log_history if "rewards/margins" in h):
    print(f"   loss {h['loss']:.3f}   preference accuracy {h['rewards/accuracies']:.2f}   "
          f"margin {h['rewards/margins']:.2f}")

# 3. The 100 held-out questions, asked without any instruction.
after, cut_after = answer(trainer.model, test_q)
print("3. replies to 100 held-out questions, no instruction:")
summary("before DPO", before, cut_before)
summary("after DPO", after, cut_after)
for q, b, a in list(zip(test_q, before, after))[:3]:
    print(f"\n   Q: {q}")
    for name, reply in (("before:", b), ("after: ", a)):
        print(textwrap.fill(f"   {name} {reply[:200]!r}", width=100, subsequent_indent=" " * 11))
```

Output from our run:

```text
1. 252 of 300 prompts give a pair (brief reply shorter than the default one)
2. 64 steps; by quarter of training:
   loss 0.512   preference accuracy 0.91   margin 0.45
   loss 0.221   preference accuracy 1.00   margin 1.76
   loss 0.121   preference accuracy 0.98   margin 2.87
   loss 0.100   preference accuracy 1.00   margin 3.32
3. replies to 100 held-out questions, no instruction:
   before DPO    64.9 words on average, 44 of 100 cut off at 128 tokens
   after DPO     10.0 words on average, 0 of 100 cut off at 128 tokens

   Q: What TV show chronicled the lives of Katy Holstrum and Congressman Glen Morley ?
   before: 'Katy Holstrum and Congressman Glen Morley are two of the most iconic characters in the
           TV series "The Showtime Show." They are portrayed by the same cast of characters, and
           their lives are intertwined'
   after:  'Katy Holstrum and Congressman Glen Morley are on TV.'

   Q: How do you make dumplings ?
   before: "Making dumplings is a delightful and simple process that requires patience, attention to
           detail, and a bit of creativity. Here's a simple recipe for you:\n\nIngredients:\n\n* 1
           cup of diced pork belly\n* 1"
   after:  'I make dumplings with a lot of flour and water.'

   Q: Name the three races unleashed by the Celestials in Marvel comics .
   before: 'In the Marvel Comics universe, the three races unleashed by the Celestials are the
           X-Men, the Fantastic Four, and the Avengers.'
   after:  "The three races unleashed by the Celestials in Marvel Comics are the X-Men, the
           Fantastic Four, and the X-Men's Superbeing."
```

What the output shows:

- **On-policy pairs are cheap to make.** 252 of the 300 training questions gave a pair. For the other 48,
  the reply under the brevity instruction was not shorter than the default reply, and those questions were
  dropped.
- **The training metrics saturate quickly.** From the second quarter on, the model preferred the chosen
  reply in almost every training pair (preference accuracy 0.98 to 1.00), and the margin kept growing,
  from 0.45 to 3.32. These are measured on the training pairs. They show that the model separates them,
  not that it learned anything general.
- **The behavior moved into the weights.** On 100 held-out questions asked with no instruction, the
  average reply shrank from 64.9 to 10.0 words, and no reply ran into the 128-token limit, against 44
  before. A behavior that needed a system prompt is now the default: context distillation worked.
- **Brevity is all it learned.** The examples show the cost. The dumpling recipe became "I make dumplings
  with a lot of flour and water", short and useless. The TV question went from an invented show name to a
  sentence with no answer at all. The Marvel answer is shorter and still wrong, naming superhero teams
  rather than races, as the base model did. The pairs differed only in length, so length is what DPO
  taught, and replies from a 135M model could not teach it facts it did not have. In practice, keep only
  chosen replies that are also good, for example as rated by a validated judge (§12.5), so that the pairs
  differ in what you want. Read samples, not only the length statistic. This log does not count empty or
  repeated replies; an evaluation you rely on should.

### GRPO: learning from a reward

When correctness can be checked by a program, the model can learn from its own attempts. **Group
Relative Policy Optimization** (GRPO, Shao et al., 2024) is the method behind DeepSeek-R1's reasoning
training (DeepSeek-AI, 2025):

1. For each prompt, sample a **group** of $G$ completions.
2. Score each with the **reward function**.
3. Compute each completion's **advantage** as its reward minus the group's mean reward, usually divided by
   the group's standard deviation.
4. Raise the probability of completions with positive advantage and lower the others, with PPO's clipping
   to keep each step small.

The group mean replaces the learned value function that PPO needs, which is what makes GRPO cheap enough
to run widely.

The advantage formula has a consequence that decides whether GRPO works on your task: **a group in which
every completion gets the same reward teaches nothing.** If the model always fails a prompt, or always
succeeds, the advantages are all zero. GRPO needs prompts that the model sometimes gets right, so the
starting model must already be partly capable, through SFT or prompting. TRL logs the share of groups with
no reward variance as `frac_reward_zero_std`; watch it.

TRL's current defaults differ from the original paper in two ways worth knowing:

- **No KL penalty against a reference model** (`beta=0.0`). Later work found it unnecessary for verifiable
  rewards, and dropping it saves a forward pass.
- **The DAPO loss** (`loss_type="dapo"`, Yu et al., 2025), which normalizes over all tokens in the batch
  rather than per completion. Otherwise long completions would get a smaller per-token weight.

The listing applies GRPO to TREC question types with SmolLM2-135M. The reward is 1 when the reply starts
with the correct label and 0 otherwise. The model is never trained on a target reply, only on that reward
for its own samples. Before training, the listing runs the check that should come before any GRPO job:
it samples a group of 8 replies for each of 48 training questions and counts the groups with no reward
variance. It does so for two prompts: the instruction alone, and the instruction with six worked
examples (one per label) as earlier turns of the chat. It then trains from the prompt that gives a
signal.

```python
"""grpo_trec.py — GRPO: learn TREC question types from a reward, never from a target reply."""
import re
from collections import Counter

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from eval_stats import mcnemar, wilson_interval
from trec import LABELS, TEST_GOLD, TEST_QUESTIONS, label_of, messages, train_split

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
GROUP = 8                                                  # sampled replies per question
tok = AutoTokenizer.from_pretrained(MODEL)
pool = train_split()
TRAIN = pool[:1000]                                        # the questions GRPO trains on

# One worked example per label, taken from training questions outside those 1,000.
SHOTS = []
for label in LABELS:
    row = next(r for r in pool[1000:] if LABELS[label_of(r)] == label)
    SHOTS += [{"role": "user", "content": row["text"]}, {"role": "assistant", "content": label}]

PROMPTS = {"the instruction alone": messages,
           "six worked examples": lambda q: messages(q)[:1] + SHOTS + messages(q)[1:]}


def first_word(text: str) -> str:
    match = re.match(r"\W*([A-Za-z]+)", text)
    return match.group(1).lower() if match else ""


def reward(completions, label, **kwargs) -> list[float]:
    """1 if the reply starts with the right label, else 0: the only signal GRPO receives."""
    return [float(first_word(c[0]["content"]) == gold) for c, gold in zip(completions, label)]


@torch.no_grad()
def replies(model, chats: list[list[dict]], **generate) -> list[str]:
    """The first word of each reply, 32 chats per batch (each chat's replies stay together)."""
    tok.padding_side, words = "left", []                   # every prompt ends where its reply starts
    for i in range(0, len(chats), 32):
        batch = tok(tok.apply_chat_template(chats[i:i + 32], add_generation_prompt=True, tokenize=False),
                    return_tensors="pt", padding=True, add_special_tokens=False)
        ids = model.generate(**batch, **generate)
        words += [first_word(t) for t in tok.batch_decode(ids[:, batch["input_ids"].shape[1]:],
                                                          skip_special_tokens=True)]
    tok.padding_side = "right"
    return words


def signal(model, prompt) -> str:
    """Before training: sample a group for each of 48 questions; how many groups would teach anything?"""
    rows = TRAIN[:48]
    words = replies(model, [prompt(r["text"]) for r in rows], max_new_tokens=8, do_sample=True,
                    temperature=1.0, num_return_sequences=GROUP)
    gold = [LABELS[label_of(r)] for r in rows for _ in range(GROUP)]
    rewards = torch.tensor([float(w == g) for w, g in zip(words, gold)]).view(-1, GROUP)
    no_signal = (rewards.std(dim=1) == 0).float().mean()
    return f"mean reward {rewards.mean():.2f}, groups with no signal (all 0 or all 1) {no_signal:.0%}"


def accuracy(model, prompt) -> torch.Tensor:
    """Greedy replies to the 500 test questions, scored on their first word."""
    words = replies(model, [prompt(q) for q in TEST_QUESTIONS], max_new_tokens=4, do_sample=False)
    correct = torch.tensor([w == LABELS[g] for w, g in zip(words, TEST_GOLD.tolist())])
    lo, hi = wilson_interval(int(correct.sum()), len(correct))
    print(f"   {correct.float().mean():.3f} ({lo:.3f}-{hi:.3f}); not a label: "
          f"{sum(w not in LABELS for w in words)}; most common: {Counter(words).most_common(3)}")
    return correct


torch.manual_seed(0)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
print(f"1. SmolLM2-135M-Instruct before training, {GROUP} sampled replies to each of 48 training questions:")
for name, prompt in PROMPTS.items():
    print(f"   {name:<23}{signal(model, prompt)}")

prompt = PROMPTS["six worked examples"]                    # the instruction alone gives GRPO nothing to use
print("\n2. Test accuracy from greedy replies (500 questions), with six worked examples, before GRPO:")
before = accuracy(model, prompt)
dataset = Dataset.from_list([{"prompt": prompt(r["text"]), "label": LABELS[label_of(r)]} for r in TRAIN])
config = GRPOConfig(output_dir="runs/grpo", learning_rate=1e-4, max_steps=150,
                    per_device_train_batch_size=32, num_generations=GROUP,     # 4 questions x 8 replies
                    max_completion_length=8, temperature=1.0, beta=0.0,     # TRL's default: no KL penalty
                    bf16=False, activation_checkpointing=False, logging_steps=0.25, save_strategy="no",
                    report_to="none", seed=0)
trainer = GRPOTrainer(model=model, reward_funcs=reward, args=config, train_dataset=dataset,
                      processing_class=tok, peft_config=LoraConfig(r=16, lora_alpha=32,
                                                                   target_modules="all-linear",
                                                                   task_type="CAUSAL_LM"))
trainer.train()
print(f"\n3. {config.max_steps} steps; by quarter of training:")
for h in (h for h in trainer.state.log_history if "reward" in h):
    print(f"   mean reward {h['reward']:.2f}   groups with no signal {h['frac_reward_zero_std']:.0%}")

print("\n4. after GRPO:")
after = accuracy(trainer.model, prompt)
broke, fixed, p = mcnemar(before.int().tolist(), after.int().tolist())
print(f"   fixed {fixed}, broke {broke}, McNemar p = {p:.2g}")
```

Output from our run:

```text
1. SmolLM2-135M-Instruct before training, 8 sampled replies to each of 48 training questions:
   the instruction alone  mean reward 0.00, groups with no signal (all 0 or all 1) 100%
   six worked examples    mean reward 0.11, groups with no signal (all 0 or all 1) 75%

2. Test accuracy from greedy replies (500 questions), with six worked examples, before GRPO:
   0.158 (0.129-0.193); not a label: 314; most common: [('location', 94), ('entity', 43), ('human', 40)]

3. 150 steps; by quarter of training:
   mean reward 0.37   groups with no signal 53%
   mean reward 0.63   groups with no signal 56%
   mean reward 0.79   groups with no signal 72%
   mean reward 0.86   groups with no signal 72%

4. after GRPO:
   0.906 (0.877-0.929); not a label: 1; most common: [('description', 148), ('entity', 114), ('number', 105)]
   fixed 377, broke 3, McNemar p = 1.3e-81
```

What the output shows:

- **The prompt decided whether GRPO could learn at all.** With the instruction alone, all 48 groups of 8
  sampled replies earned the same reward, zero: GRPO would have had nothing to learn from. An earlier
  version of this listing trained from that prompt anyway. After 150 steps (47 minutes), test accuracy was
  0.000 before and after, the commonest first words were "the", "a" and "an" (the model answered the
  question instead of naming its type), and the share of groups with no signal stayed at 99 to 100% in
  every quarter of training. With six worked examples, the mean reward was only 0.11, but a quarter of the
  groups (12 of 48) contained both right and wrong replies, and those are what GRPO learns from.
- **A reward alone taught the task.** Greedy test accuracy rose from 0.158 (0.129 to 0.193) to 0.906
  (0.877 to 0.929): 377 wrong answers became right and 3 right ones became wrong, and the replies that
  were not a label at all fell from 314 to 1. The model never saw a target reply, only a 0 or 1 for each
  of its own samples.
- **Success shrinks the signal.** The mean training reward rose from 0.37 in the first quarter to 0.86 in
  the last, while the share of groups with no signal fell to 53% and then climbed back to 72%. Groups the
  model now answers correctly every time are all ones, and they teach nothing, just like the all-zero
  groups at the start. Learning slows as the model improves; harder prompts, or larger groups, keep the
  signal alive.
- **It is slow on a CPU.** 150 steps of 4 questions × 8 replies, 4,800 sampled replies on 600 training
  questions, took 3 hours 10 minutes, about 72 seconds per step, although the replies averaged about two
  tokens. Each step samples, scores and trains, and the sampling repeats for every step.
- **What it does not show.** One seed and one task. The reward checks only the first word, which is
  exactly the behavior wanted here; on open-ended tasks, a check that easy to satisfy teaches the format,
  not the content (reward hacking). Read samples during training, not only the reward curve.

### Choosing a method

| You have | Use | Watch out for |
|---|---|---|
| Demonstrations of the desired outputs | SFT (§8.10) | Copying the demonstrations' mistakes |
| Pairs of better and worse replies | DPO, after SFT if the format is new | Learning surface features of the chosen replies, such as length |
| Single replies rated good or bad | KTO | Imbalanced good and bad sets |
| A program that checks correctness | GRPO (RL with verifiable rewards) | Rewards the model can game; prompts that are always or never solved |
| A learned reward model | PPO or GRPO with that reward | Reward hacking: the policy finds the reward model's blind spots |

> [!WARNING]
> **Common mistakes**
> - **Reward hacking.** A reward that checks a format but not the content teaches the format. Read samples
>   during training, not only the reward curve.
> - **Preference data with a length bias.** If chosen replies are usually longer, DPO teaches length, a
>   well-documented failure (Park et al., 2024). Balance or control for it.
> - **Skipping SFT.** Preference methods refine behavior the model can already produce; they are poor at
>   teaching a new format from scratch.
> - **A β or learning rate copied from a full fine-tuning recipe.** Adapter training needs larger learning
>   rates (TRL's DPO and GRPO defaults are 1e-6, a full fine-tuning value).

> **Key takeaways**
> - DPO on the model's own replies moved brevity into the weights: 64.9 to 10.0 words per reply with no
>   instruction. Content went too, because pairs that differ only in length teach length.
> - A GRPO group in which every reply gets the same reward teaches nothing. Check `frac_reward_zero_std`
>   before and during training.
> - From the instruction alone, no group had signal, and an earlier run learned nothing in 150 steps. With
>   six worked examples, a quarter of the groups had signal, and a 0-or-1 reward alone took SmolLM2-135M
>   from 0.158 to 0.906 on the test set. As the model improved, more groups became all-correct and the
>   signal shrank.
> - Choose by the data you have: demonstrations for SFT, pairs for DPO, single ratings for KTO, a checker
>   for GRPO.

---

## 8.12 Evaluating Fine-Tuned Models

> **In plain words.** A fine-tune is a change that other people depend on, so it gets the checks any risky
> change gets. Did the target metric improve beyond noise? Does it hold up when the input changes? What
> else did it break? Is it still safe?

A fine-tune is a change to a model that other people depend on, and it needs the evaluation any risky
change gets: does it do what it was for, and what else did it change? Four questions cover most of it:

1. **Did the target metric improve, beyond noise?** Report the score on a held-out test set with a
   confidence interval, against the prompted baseline, with a paired test on the same questions (§1.3,
   §4.10). Sections 8.10 and 8.11 did this.
2. **Does it hold up when the input changes?** A fine-tune can latch onto the exact training prompt. Test
   it with reworded instructions, a different or missing system prompt, and inputs from outside the
   training distribution. Production traffic will supply all three.
3. **What did it break?** Measure general capabilities the application still relies on (knowledge,
   instruction following, other tasks, the chat format) before and after.
4. **Is it still safe?** Fine-tuning can erode safety behavior even on benign data (Qi et al., 2023).
   Re-run the safety and refusal evaluations of the base model on the fine-tuned one before it ships
   (§11.16, §12.8).

The listing applies the second and third questions to the 1,500-example TREC adapter of §8.10:

- The task is scored with the training prompt, a reworded prompt and no instruction at all.
- General knowledge is measured as 5-shot MMLU geography accuracy, scored as in Chapter 3 (§3.12).
- The base and tuned models answer three ordinary requests.

```python
"""eval_tuned.py — beyond the target metric: prompt changes, general knowledge, behavior outside the task."""
import copy
import textwrap

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM

from eval_stats import mcnemar, wilson_interval
from sft_lora import tok
from trec import INSTRUCTION, MODEL, accuracy_on_test

torch.set_grad_enabled(False)
base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
tuned = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32),
                                  "adapters/trec-1500").eval()            # trained by sft_lora.py


def accuracy(correct: torch.Tensor) -> str:
    lo, hi = wilson_interval(int(correct.sum()), len(correct))
    return f"{correct.float().mean():.3f} ({lo:.3f}-{hi:.3f})"


# 1. The target task, with the training prompt and with prompts the adapter never saw.
prompts = {"training prompt": INSTRUCTION,
           "reworded prompt": "What kind of answer does this question ask for? Answer with one of: "
                              "abbreviation, description, entity, human, location, number.",
           "no instruction": None}            # Qwen's template then adds its default
print(f"1. TREC test accuracy   {'base model':<22}{'LoRA, 1,500 examples':<22}")
for name, system in prompts.items():
    print(f"   {name:<20}{accuracy(accuracy_on_test(base, tok, system)):<22}"
          f"{accuracy(accuracy_on_test(tuned, tok, system)):<22}")

# 2. General knowledge: MMLU high-school geography, 5-shot, scored as in Chapter 3 (§3.12).
LETTERS = ["A", "B", "C", "D"]
dev = load_dataset("cais/mmlu", "high_school_geography", split="dev")
test = load_dataset("cais/mmlu", "high_school_geography", split="test")


def mmlu_item(row, answer=True) -> str:
    lines = [row["question"].strip()] + [f"{l}. {c}" for l, c in zip(LETTERS, row["choices"])]
    return "\n".join(lines) + "\nAnswer:" + (f" {LETTERS[row['answer']]}\n" if answer else "")


header = "The following are multiple choice questions about high school geography.\n\n"
shots = "\n".join(mmlu_item(r) for r in dev) + "\n"
letter_ids = [tok(" " + l, add_special_tokens=False)["input_ids"][-1] for l in LETTERS]
gold = torch.tensor(test["answer"])
mmlu = {}
for name, model in (("base model", base), ("LoRA, 1,500 examples", tuned)):
    prefix = model(tok(header + shots, return_tensors="pt")["input_ids"], use_cache=True).cache   # once
    preds = []
    for r in test:
        ids = tok(mmlu_item(r, answer=False), return_tensors="pt", add_special_tokens=False)["input_ids"]
        logits = model(ids, cache=copy.deepcopy(prefix), use_cache=True, logits_to_keep=1).logits
        preds.append(logits[0, -1, letter_ids].argmax().item())
    mmlu[name] = torch.tensor(preds) == gold
    print(f"2. MMLU geography, {name:<22}{accuracy(mmlu[name])}")
lost, gained, p = mcnemar(mmlu["base model"].int().tolist(), mmlu["LoRA, 1,500 examples"].int().tolist())
print(f"   right only before tuning {lost}, only after {gained}, McNemar p = {p:.2g}")

# 3. Outside the task: ordinary requests, with no system prompt.
for request in ("What is the capital of Australia?", "Write one sentence about autumn.",
                "How do I reverse a list in Python?"):
    ids = tok.apply_chat_template([{"role": "user", "content": request}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True)
    print(f"\n3. {request}")
    for name, model in (("base", base), ("LoRA", tuned)):
        out = model.generate(**ids, max_new_tokens=30, do_sample=False)
        reply = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        print(textwrap.fill(f"   {name}: {reply!r}", width=100, subsequent_indent=" " * 9))
```

Output from our run:

```text
1. TREC test accuracy   base model            LoRA, 1,500 examples
   training prompt     0.560 (0.516-0.603)   0.974 (0.956-0.985)
   reworded prompt     0.460 (0.417-0.504)   0.976 (0.959-0.986)
   no instruction      0.366 (0.325-0.409)   0.656 (0.613-0.696)
2. MMLU geography, base model            0.566 (0.496-0.633)
2. MMLU geography, LoRA, 1,500 examples  0.551 (0.481-0.618)
   right only before tuning 11, only after 8, McNemar p = 0.65

3. What is the capital of Australia?
   base: 'The capital of Australia is Canberra.'
   LoRA: 'The capital of Australia is Canberra.'

3. Write one sentence about autumn.
   base: 'Autumn is the season of change and transition, as leaves fall from trees, temperatures
         drop, and the air becomes cooler and crisp.'
   LoRA: 'Autumn is a season of change and beauty, marked by the transition from summer to winter,
         with its vibrant colors, crisp air, and gentle winds'

3. How do I reverse a list in Python?
   base: "To reverse a list in Python, you can use the `reverse()` method or the slicing technique.
         Here's how you can do it:\n\n### Using"
   LoRA: "To reverse a list in Python, you can use the `reverse()` method or the slicing technique.
         Here's how you can do it:\n\n### Using"
```

What the output shows:

- **Rewording the instruction costs the adapter nothing; removing it costs a third.** With a reworded
  prompt it never saw, the adapter scored 0.976, the same as with its training prompt (0.974). With no
  instruction at all, when Qwen's template inserts its default system prompt, it fell to 0.656 (the same
  figure as Chapter 4's best prompt, by coincidence). That is still far above the base model without an
  instruction (0.366), so part of the task moved into the weights, but it is far below the adapter's own
  0.974. The base model lost 10 points to the rewording (0.560 to 0.460), so the fine-tune is less
  sensitive to wording than the prompted model. For serving: send the instruction the model was trained
  with, and test the variants your traffic will contain.
- **No measurable loss of general knowledge, within what 198 questions can show.** MMLU geography went
  from 0.566 to 0.551; 11 questions were right only before tuning and 8 only after (p = 0.65). The
  intervals are about ±7 points wide, so a loss of a few points cannot be ruled out. A broader suite would
  be needed for that, built from what the application relies on.
- **Ordinary requests are unchanged.** Asked about Canberra, autumn and Python lists without the TREC
  instruction, the adapted model answers like the base model, word for word in two of the three cases
  (both replies stop at the 30-token limit). It did not learn to answer everything with a label: every
  training example carried the TREC system prompt, and the change shows up mainly in that context. Three
  requests are a spot check, not an evaluation.

### Making evaluation routine

- **Freeze the evaluation suite with the first model,** and run every later candidate through all of it:
  target task, robustness variants, general capability, safety. The suite should change less often than
  the model.
- **Compare on the same questions.** Paired tests (McNemar for accuracy, paired bootstrap for continuous
  scores) are far more sensitive than comparing two independent confidence intervals.
- **Look at the flips,** not only the totals. Questions that the new model gets wrong but the old one got
  right are the regressions users will report (§4.10).
- **Use LLM judges carefully** for open-ended outputs. Validate the judge against human labels on your
  task, and use pairwise comparisons with both orders (§12.5).
- **Gate the release.** A candidate ships only if it beats the current model on the target metric and
  stays within agreed limits everywhere else (§12.9).

> [!WARNING]
> **Common mistakes**
> - **Evaluating only on data like the training set.** A fine-tune always looks good on its own
>   distribution; the regressions live elsewhere.
> - **Reporting the best of several runs, or tuning on the test set.** Both inflate the score. Use a
>   validation split for choices, and the test set once.
> - **Ignoring the cost of narrowness.** A model that answers everything with a label is fine for a
>   classifier endpoint and broken as a chat assistant. Decide which you are building, and route
>   requests accordingly.

> **Key takeaways**
> - With a reworded instruction the adapter scored 0.976, no loss. With no instruction it scored 0.656,
>   against 0.974 with it: serve it with its training instruction.
> - MMLU geography went from 0.566 to 0.551 (p = 0.65): no measurable loss, but 198 questions cannot rule
>   out a few points.
> - Ordinary requests were answered as before, word for word in two of the three cases.
> - Freeze the suite, compare on the same questions with paired tests, read the flips, and gate the
>   release.

---

## 8.13 Model Merging

> **In plain words.** Merging means two different things. Folding an adapter into its base model gives an
> ordinary model that computes the same function. Combining several fine-tunes into one model tries to
> keep all their skills at once, which works only if their changes do not interfere.

"Merging" means two different things in fine-tuning, and both are useful:

- **Merging an adapter into its base model.** Compute $W + \frac{\alpha}{r}BA$ once for every adapted
  matrix, and the adapter disappears into an ordinary model. Inference then costs exactly what the base
  model costs, and any serving engine can run the result without adapter support. The price is
  flexibility: a merged model serves one fine-tune, and switching tasks means loading another model.
- **Merging several fine-tunes into one model.** Combine the weight changes of models fine-tuned on
  different tasks, in the hope that the result can do all of them. This **task arithmetic** (Ilharco et
  al., 2023) treats each fine-tune's change as a vector that can be added. Its refinements reduce the
  interference between the vectors: **TIES** (Yadav et al., 2023) keeps only each vector's largest entries
  and resolves sign conflicts by majority, and **DARE** (Yu et al., 2024) randomly drops entries and
  rescales the rest.

For LoRA adapters, PEFT's `add_weighted_adapter` offers both exact and approximate combinations:

- **`cat`** concatenates the adapters' matrices, so that the result is exactly the weighted sum of their
  updates, at the combined rank.
- **`svd`** computes that exact sum and truncates it back to a single rank with a singular value
  decomposition.
- **`linear`**, **`ties`** and the DARE variants combine the $A$ and $B$ factors separately. That is
  cheaper, but only an approximation, because $(\sum B_i)(\sum A_i)$ contains cross terms $B_i A_j$ that
  neither adapter learned. PEFT's documentation calls `linear` "a very rough approximation".

The listing first merges the TREC adapter into the base model and checks that nothing changed. It then
trains a second adapter for sentiment (500 SST-2 sentences) and combines the two in four ways. Each
combination is scored on both tasks.

```python
"""merge_adapters.py — folding an adapter into the weights, and merging two task adapters into one."""
import time

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM

from sft_lora import tok, train_lora
from trec import MODEL, accuracy_on_test, label_scores, messages

SST_SYSTEM = "Classify the sentiment of the movie review. Reply with exactly one word: positive or negative."
SST_LABELS = ["negative", "positive"]                   # SST-2's label ids: 0 negative, 1 positive
sst = load_dataset("stanfordnlp/sst2")
val = sst["validation"]                                 # 872 labelled sentences (the test labels are hidden)


def sst_accuracy(model) -> float:
    scores = label_scores(model, tok, val["sentence"], system=SST_SYSTEM, labels=SST_LABELS)
    return (scores.argmax(-1) == torch.tensor(val["label"])).float().mean().item()


def trec_accuracy(model) -> float:
    return accuracy_on_test(model, tok).float().mean().item()


# 1. A second adapter, for sentiment: 500 training sentences, 2 epochs.
rows = sst["train"].shuffle(seed=0).select(range(500))
trainer, seconds = train_lora([messages(r["sentence"], SST_LABELS[r["label"]], system=SST_SYSTEM)
                               for r in rows], "sst2-500", epochs=2)
trainer.model.save_pretrained("adapters/sst2-500")
print(f"1. sentiment adapter: {trainer.state.global_step} steps in {seconds / 60:.1f} min")
del trainer

# 2. Merging an adapter into the base weights: W + (alpha / r) B A, computed once.
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32),
                                  "adapters/trec-1500").eval()
batch = tok(["What is the tallest mountain in Africa?"] * 8, return_tensors="pt")


def timed(m) -> tuple[torch.Tensor, float]:
    with torch.no_grad():
        m(**batch)                                      # warm-up
        start = time.perf_counter()
        for _ in range(10):
            logits = m(**batch).logits
    return logits, (time.perf_counter() - start) / 10


adapter_logits, adapter_s = timed(model)
merged = model.merge_and_unload()                       # a plain transformers model again
merged_logits, merged_s = timed(merged)
print(f"2. merged vs adapter: max logit difference {(merged_logits - adapter_logits).abs().max():.1e}; "
      f"forward pass {adapter_s * 1000:.0f} ms with the adapter, {merged_s * 1000:.0f} ms merged")
del model, merged

# 3. Two task adapters in one model, combined four ways.
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32),
                                  "adapters/trec-1500", adapter_name="trec")
model.load_adapter("adapters/sst2-500", adapter_name="sst2")
for kind, extra in (("cat", {}), ("svd", {}), ("linear", {}), ("ties", {"density": 0.5})):
    model.add_weighted_adapter(["trec", "sst2"], [1.0, 1.0], adapter_name=kind, combination_type=kind,
                               **extra)
print(f"\n3. {'model':<34}{'TREC accuracy':>14}{'SST-2 accuracy':>16}")
with model.disable_adapter():
    print(f"   {'base model':<34}{trec_accuracy(model):>14.3f}{sst_accuracy(model):>16.3f}")
for name, label in (("trec", "TREC adapter only"), ("sst2", "sentiment adapter only"),
                    ("cat", "both: cat (exact sum, rank 32)"), ("svd", "both: svd (sum cut to rank 16)"),
                    ("linear", "both: linear (factors summed)"), ("ties", "both: ties, density 0.5")):
    model.set_adapter(name)
    print(f"   {label:<34}{trec_accuracy(model):>14.3f}{sst_accuracy(model):>16.3f}", flush=True)
```

Output from our run:

```text
1. sentiment adapter: 126 steps in 24.5 min
2. merged vs adapter: max logit difference 9.0e-05; forward pass 969 ms with the adapter, 977 ms merged

3. model                              TREC accuracy  SST-2 accuracy
   base model                                 0.560           0.920
   TREC adapter only                          0.974           0.906
   sentiment adapter only                     0.544           0.916
   both: cat (exact sum, rank 32)             0.976           0.915
   both: svd (sum cut to rank 16)             0.976           0.915
   both: linear (factors summed)              0.968           0.905
   both: ties, density 0.5                    0.966           0.915
```

What the output shows:

- **Merging is exact, up to float32 rounding.** The merged model's logits match the adapter model's within
  $9.0 \times 10^{-5}$: it is the same function.
- **No measurable speedup on this CPU.** One forward pass over 8 short sequences took 969 ms with the
  adapter and 977 ms merged. A rank-16 adapter adds about 2% to the multiply-adds per token (8.8 million
  against 494 million), which disappears in the timing noise. On this hardware, merge for simplicity and
  for engines without adapter support, not for speed.
- **The second task was too easy to test interference hard.** The base model already scores 0.920 on SST-2
  with the sentiment instruction, and the sentiment adapter alone scored 0.916: it had nothing to add. A
  second task that the base model fails would be a stronger test of interference.
- **The exact combinations kept both tasks.** `cat` and `svd` scored 0.976 on TREC and 0.915 on SST-2, as
  good as each adapter alone on its own task. Cutting the rank-32 sum back to rank 16 with `svd` lost
  nothing measurable. The approximations, `linear` (0.968 and 0.905) and `ties` (0.966 and 0.915), came
  within about a point; the listing does not test differences that small. Prefer the exact methods, and
  evaluate every task the merged model must serve.

### When merging fits

- **Merge an adapter into its base** for serving a single fine-tune with the lowest latency, or for
  engines and formats without adapter support (GGUF, many exporters). Keep the adapter file as well; it is
  the small, versionable artifact.
- **Keep adapters separate** when one deployment serves several fine-tunes, such as per-customer or
  per-task adapters. Serving engines can switch adapters per request (§8.14).
- **Merge several fine-tunes** only with an evaluation of every task involved, as above. The open-model
  community uses tools such as mergekit to merge full models, and merged models often rank well on public
  leaderboards. Your own tasks decide whether a merge works.

> **Key takeaways**
> - Merged and adapter logits matched within $9.0\times10^{-5}$; on a CPU, merging did not change the
>   speed measurably (969 against 977 ms).
> - The exact combinations (`cat`, `svd`) kept both tasks: TREC 0.976, SST-2 0.915. The approximate ones
>   (`linear`, `ties`) came within about a point.
> - Evaluate every task that a merged model must serve.

---

## 8.14 Quantizing and Serving Fine-Tuned Models

> **In plain words.** A fine-tune reaches users either merged and quantized, or as an adapter loaded per
> request on a shared base model. Quantization error falls unevenly on what a model can do, so whatever
> you ship must be evaluated on its own task in its final form.

A fine-tuned model reaches users through one of two paths:

- **Merge, quantize, serve.** Merge the adapter into the base (§8.13), quantize the merged model for the
  target hardware, and serve it like any other model. This gives the lowest latency for a single
  fine-tune.
- **One base, many adapters.** Serve the base model once and load adapters per request. One GPU can serve
  dozens of fine-tunes, for different customers, tasks or experiment arms, at the memory cost of one model
  plus the adapters.

### Does the fine-tune survive quantization?

Quantization error (§3.10) is not spread evenly over what a model can do. A fine-tune is a small change
to the weights, and rounding them to 4 bits could, in principle, erase part of it. The only way to know is
to measure the fine-tuned model's own task after quantization. The listing merges the 1,500-example TREC
adapter and rounds the merged model's projections three ways: int8, NF4 (§8.7) and int4, each with one
scale per 64 weights. It then scores each version on the test set against the unquantized merged model.
As in §8.7, the weights are rounded and stored back in float32. This measures the quality effect; the
memory and speed gains need the real low-bit kernels of a serving engine.

```python
"""quantize_tuned.py — does fine-tuning survive quantization? The merged TREC model at 8 and 4 bits."""
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from nf4 import BLOCK, INT4, NF4, projections, quantize_
from sft_lora import report, tok
from trec import MODEL, accuracy_on_test

torch.set_grad_enabled(False)


@torch.no_grad()
def int8_(model):
    """Blockwise int8: round w / absmax * 127 per block of 64 (the 255 levels make a lookup wasteful)."""
    for lin in projections(model):
        blocks = lin.weight.reshape(-1, BLOCK)
        scale = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
        lin.weight.copy_((torch.round(blocks / scale) * scale).reshape(lin.weight.shape))
    return model


def merged_model():
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    return PeftModel.from_pretrained(base, "adapters/trec-1500").merge_and_unload().eval()


base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
n_proj = sum(lin.weight.numel() for lin in projections(base))
n_rest = sum(p.numel() for p in base.parameters()) - n_proj
del base


def size_mb(bits: float) -> float:
    """Projections at `bits` per weight (scales included), everything else in 16-bit."""
    return (n_proj * bits + n_rest * 16) / 8 / 2**20


reference = accuracy_on_test(merged_model(), tok)
print(f"{'merged LoRA model (size)':<28}{'accuracy (95% CI)':<20}   vs unquantized, 500 test questions")
report(f"unquantized ({size_mb(16):.0f} MB)", reference)          # size if stored in 16-bit
for name, quantize, bits in (("int8", int8_, 8 + 32 / BLOCK),
                             ("NF4", lambda m: quantize_(m, NF4), 4 + 32 / BLOCK),
                             ("int4", lambda m: quantize_(m, INT4), 4 + 32 / BLOCK)):
    report(f"{name}, blocks of 64 ({size_mb(bits):.0f} MB)", accuracy_on_test(quantize(merged_model()), tok),
           reference)
```

Output from our run:

```text
merged LoRA model (size)    accuracy (95% CI)      vs unquantized, 500 test questions
unquantized (942 MB)        0.974 (0.956-0.985)
int8, blocks of 64 (622 MB) 0.974 (0.956-0.985)   fixed   0, broke   0, McNemar p = 1
NF4, blocks of 64 (452 MB)  0.982 (0.966-0.991)   fixed   4, broke   0, McNemar p = 0.13
int4, blocks of 64 (452 MB) 0.490 (0.446-0.534)   fixed   4, broke 246, McNemar p = 1.9e-52
```

What the output shows:

- **int8 changed nothing.** All 500 predictions match the unquantized merged model's (0 fixed, 0 broken).
- **NF4 kept the fine-tune.** It scored 0.982 against 0.974, with 4 questions fixed, none broken, and p =
  0.13. That is not an improvement: rounding noise happened to tip four borderline questions the right
  way. The fine-tune survives 4-bit NF4.
- **int4 destroyed it.** With the same 4 bits and the same blocks of 64, evenly spaced levels dropped the
  accuracy to 0.490, breaking 246 answers. The only difference from NF4 is where the 16 levels sit. In
  §8.7, the same change raised WikiText-2 perplexity by 26%; here it halved the task accuracy. Aggregate
  measures can understate what quantization does to a specific task, so measure the task itself.
- **The embeddings keep a small model large.** The model takes 942 MB at 16 bits, 622 MB in int8 and 452
  MB in 4 bits. The projections shrink, but in this accounting the embedding matrix, 136 million of the
  494 million parameters, stays at 16 bits, 260 MB. In a 7B model the projections dominate, and 4 bits
  come closer to a quarter of the 16-bit size.

### Serving engines for fine-tuned models

The commands below show the two paths with common engines; they were not run for this book.

**Many adapters on one base with vLLM.** vLLM loads LoRA adapters next to the base model and applies the
right one per request, batching requests for different adapters together:

```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct --enable-lora \
    --lora-modules trec=./adapters/trec-1500 --max-lora-rank 16
```

A client then selects the adapter by name with the OpenAI SDK:
`client.chat.completions.create(model="trec",
...)`. Requests with `model="Qwen/Qwen2.5-0.5B-Instruct"` still reach the base model.

**A merged, quantized model on a CPU with llama.cpp.** Save the merged model with `save_pretrained`, then
convert it to GGUF and quantize it with the tools in the llama.cpp repository:

```bash
python convert_hf_to_gguf.py ./trec-merged --outfile trec-f16.gguf --outtype f16
llama-quantize trec-f16.gguf trec-q4_k_m.gguf Q4_K_M
llama-server -m trec-q4_k_m.gguf --port 8080          # an OpenAI-compatible endpoint, as in §7.2
```

For GPUs, AWQ and GPTQ checkpoints served by vLLM, or FP8 on recent NVIDIA hardware, play the role that
GGUF plays on CPUs (§3.10, §3.11). AWQ and GPTQ choose their rounding with calibration data. Calibrate
with inputs from the fine-tuned task, not only with generic web text, so that the quantization preserves
what the fine-tune added.

> [!WARNING]
> **Common mistakes**
> - **Evaluating the 16-bit model and shipping the 4-bit one.** Run the task evaluation on exactly the
>   artifact that is deployed.
> - **Serving the adapter on a different base revision or precision than it was trained on.** Record both
>   with the adapter (§8.6), and evaluate the served combination.
> - **Forgetting the chat template in the converted model.** GGUF files carry the template from the
>   tokenizer configuration. Check that the served prompt matches the training format (§8.3).

> **Key takeaways**
> - int8 changed none of the 500 predictions, and NF4 kept the fine-tune (0.982 against 0.974, p = 0.13).
> - int4, with the same 4 bits, collapsed to 0.490. Perplexity understated the damage: measure the task.
> - vLLM serves many LoRA adapters on one base model; llama.cpp serves merged GGUF models on CPUs.
> - Calibrate AWQ and GPTQ with inputs from the fine-tuned task.

---

## 8.15 RAG, Fine-Tuning or Both

> **In plain words.** Retrieval and fine-tuning solve different problems. Retrieval brings in facts that
> can be updated, cited and filtered per user; fine-tuning changes how the model behaves. Many-shot
> prompting competes with fine-tuning for behavior, at a cost paid on every request.

Section 8.1 drew the line: retrieval for knowledge, fine-tuning for behavior. Real systems blur it, so it
helps to compare the two on the properties that decide architectures:

| Property | RAG (Chapter 6) | Fine-tuning |
|---|---|---|
| Adds new facts | Yes, reliably, as long as retrieval finds them | Poorly; new facts are learned slowly and raise hallucination (Gekhman et al., 2024) |
| Freshness | Minutes: re-index a document | A new training run, evaluation and deployment |
| Citations and audit | Natural: the passages are the evidence | None: the model cannot say where a weight came from |
| Access control | Per query, at retrieval (§6.10) | None: whatever is trained in is available to every user |
| Changes format, style, decision rules | Only through the prompt | Yes, durably |
| Cost per request | Higher: retrieved passages add prompt tokens | Lower: shorter prompts, possibly a smaller model |
| Up-front cost | An ingestion pipeline and an index | A training set, training runs and an evaluation suite |
| Failure mode | Retrieval misses; the model ignores or misreads the context | Regressions outside the task; stale behavior |

Two rows settle most decisions. **Access control** alone rules fine-tuning out for knowledge that not
every
user may see: a fact in the weights cannot be filtered per user, and a model can be coaxed into revealing
what it was trained on. **Freshness** rules it out for anything that changes faster than you can retrain
and re-evaluate.

### Fine-tuning or many-shot prompting

Fine-tuning also competes with the prompt. Chapter 4 put a handful of examples in the prompt (§4.3), and
long context windows make room for hundreds or thousands. With that many examples, **many-shot
in-context learning** improves well beyond few-shot prompting on many tasks, and on some it performs
comparably to fine-tuning (Agarwal et al., 2024). Bertsch et al. (2025) found accuracy still rising with
thousands of demonstrations on classification tasks with many labels. They also found fine-tuning more
data-hungry than in-context learning, though with enough data it can do better.

The trade is between a cost per request and a cost up front:

- **Many-shot prompting** needs no training run, changes as fast as you can edit the examples, and works
  with any hosted model. Every request pays for the examples, in tokens and in prefill latency. Prefix
  caching (§11.6) reduces that cost but does not remove it, and the examples still occupy memory in the
  serving engine for every request.
- **Fine-tuning** pays once for training and evaluation, then serves with a short prompt, possibly on a
  much smaller model.

Chapter 4's runs (§4.3) put numbers on the prompt side for our task. Zero-shot, the instruction prefix was
35 tokens, and the model scored 56.0% on the TREC test set. The best prompt, label definitions plus six
examples, used 337 tokens for 65.6%. Eighteen examples (439 tokens) scored 61.4%, no better than six:
a 0.5-billion-parameter model gains little from a longer prompt. The fine-tuned model of §8.10 needs
only the 35-token instruction.

The choice usually follows from volume and change. A task that changes weekly, or runs a few thousand
times a day, belongs in the prompt. A stable task at high volume, or one that must run on a small model
for latency or privacy, is worth fine-tuning, once prompting has set the baseline the fine-tune has to
beat.

### Both

The combinations are often the best answer:

- **Fine-tune the retriever.** An embedding model fine-tuned on your queries and documents improves recall
  where general embeddings fail (§5.3 and Lab 5.6 show how).
- **Fine-tune the generator to use retrieval.** RAFT (Zhang et al., 2024) trains the model on questions
  paired with retrieved documents, including distractor documents that do not contain the answer, and on
  answers that quote the relevant passage. The model learns to find and use the evidence and to ignore the
  distractors, the generation failures that Chapter 6 measured (§6.12).
- **Fine-tune for the format, retrieve for the facts.** A support assistant fine-tuned on the company's
  answer style and escalation rules, with product facts and policies retrieved at query time.
- **Distill a RAG system.** Use a large model with retrieval as the teacher (§8.9), and fine-tune a small
  model on its grounded answers, still with retrieval at serving time, to cut cost.

> [!IMPORTANT]
> **Interview focus:** "RAG or fine-tuning?" is rarely an either-or question in interviews. The expected
> answer separates knowledge from behavior, names the constraints that decide it (freshness, access
> control, citations, cost per request), and proposes the combination that fits. Mention that facts in
> weights cannot be permission-filtered; interviewers listen for it.

> **Key takeaways**
> - Access control and freshness rule fine-tuning out for knowledge: a fact in the weights cannot be
>   filtered per user.
> - Prompting pays on every request (337 tokens for 65.6% on TREC); fine-tuning pays once and then serves
>   with a 35-token instruction (97.4%).
> - Prompt for tasks that change often or run rarely; fine-tune stable, high-volume tasks, or tasks that
>   must run on a small model.
> - Often the answer is both: fine-tune the retriever or the generator's use of context, and retrieve the
>   facts.

---

## 8.16 End-to-End Fine-Tuning Walkthrough

> **In plain words.** A fine-tune that matters is a loop, not a one-off: set the release bar, measure
> baselines, build the data, run a pilot, train, evaluate, package, release in stages, monitor, and feed
> production samples back into the data. Most of the effort goes into the data and the evaluation, not
> into the training run.

The previous sections took fine-tuning apart. This one puts it back together as the sequence a team
follows to take a fine-tune from the first idea to production and keep it there. The running example is
this chapter's TREC classifier, and each step points to the section with the details.

```mermaid
flowchart TB
    T["1. Task, metric<br/>and release bar"] --> B["2. Baselines: prompting<br/>and a classical model"]
    B --> D["3. Data: collect, clean,<br/>deduplicate, split"]
    D --> P["4. Pilot: check the loss mask,<br/>overfit a tiny set"]
    P --> C["5. Learning curve<br/>and a few settings"]
    C --> E("6. Evaluation suite:<br/>target, robustness,<br/>regressions, safety")
    E -- "below the bar" --> D
    E -- "passes" --> K["7. Package: adapter,<br/>manifest, model card"]
    K --> S["8. Serve: shadow traffic,<br/>then a canary"]
    S --> M["9. Monitor and label<br/>production samples"]
    M -- "drift or new labels" --> D
```

*Figure 8.6 — The fine-tuning lifecycle. The release bar is set before training; the evaluation suite
decides whether a candidate ships; production data feeds the next training set.*

The figure is a loop, not a line. Two arrows lead back to the data, and that is where most of the work
goes. A candidate that fails the evaluation usually needs better or more data, rarely different
hyperparameters. A model in production keeps meeting inputs its training set did not cover, and samples
of that traffic, labeled, become the next training set. The release bar at the top and the evaluation
suite in the middle stay fixed while the data and the model change around them.

### 1. Task, metric and release bar

Write down what the model must do, how it will be measured, and what result ships, before any training.
For our classifier: accuracy on the 500 TREC test questions, scored by label (§8.10). It must beat the
best prompt of Chapter 4 with a paired test at $p < 0.05$, and lose no more than a few points of MMLU
geography accuracy. A bar set after seeing the results tends to move to wherever the results landed.

Include the operating constraints in the bar: latency, cost per request, the hardware it must run on,
and whether the data may leave your infrastructure. They decide the model size and the serving path as
much as accuracy does.

### 2. Baselines

Measure the cheapest working solutions first. Every later number is compared with them.

- **Prompting** on the target model: zero-shot, few-shot, and the best prompt you can build in a day. For
  TREC, Chapter 4 reached 56.0% zero-shot and 65.6% with definitions and six examples.
- **A classical model** on embeddings, such as the logistic regression of §8.9. If it reaches the bar, you
  need neither an LLM nor a fine-tune for this task. Classification and routing tasks often end here.
- **A larger model with a prompt,** if one is allowed. It shows how much a fine-tuned small model has to
  make up, and it can serve as the teacher for distillation (§8.9).

### 3. Data

Collect examples from real inputs where possible. Clean them with the checks of §8.8: exact and near
duplicates, conflicting labels, leaks between training and test data, lengths under the chat template,
and class balance. Split off a validation set for decisions and a test set used once per candidate.
Hash the training set so that the manifest of step 7 can name exactly what the model saw.

### 4. Pilot

Run two cheap checks before any long run:

- **Inspect the loss mask** on a few examples (§8.3). Only the reply tokens, including the end-of-turn
  token, should be trained.
- **Overfit a tiny set.** Train on 20–50 examples for many epochs; the training loss should approach zero
  and the model should reproduce those labels. If it cannot, the problem is a bug in the data format, the
  template, the mask or the learning rate. More data will not fix it.

### 5. Learning curve and settings

Train on increasing amounts of data before committing to labeling more. Section 8.10 trained on 60, 300
and 1,500 examples. Where the curve still rises, more data is the best investment; where it flattens, the
data's quality or the model's size limits the result. Then try a few settings on the validation set:
learning rate first, then epochs, then rank (§8.6). Large grid searches rarely pay off for LoRA.

### 6. Evaluation

Run the frozen suite of §8.12 on every candidate: the target metric against the baselines with a paired
test, the robustness variants, the general capabilities the application needs, and the safety
evaluations. A candidate that fails returns to step 3 with a note of which questions it got wrong.

### 7. Package

An adapter file alone does not say how it was made. Store it with a **manifest** that records everything
needed to audit or reproduce it: the base model's exact revision, a hash of the training data, every
training setting, the code version, the library versions and the evaluation results. A **model card**
adds what the manifest cannot: intended use, known limitations and the evaluation summary, in prose.
Model registries (§12.10) store both with each version.

The listing writes the manifest for the 1,500-example adapter. `sft_lora.py` saved its settings and test
accuracy next to the adapter, and the listing adds the rest. It then shows the check a deployment
pipeline runs: compute the same description again and compare. A training set shuffled differently
changes the data hash, and the check reports it.

```python
"""manifest.py — record what produced a fine-tuned adapter, so that it can be audited and reproduced."""
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

from huggingface_hub import try_to_load_from_cache

from trec import LABELS, MODEL, label_of, messages, train_split

ADAPTER = Path("adapters/trec-1500")
KEPT_SETTINGS = ["num_train_epochs", "per_device_train_batch_size", "learning_rate", "lr_scheduler_type",
                 "warmup_steps", "weight_decay", "assistant_only_loss", "max_length", "bf16", "seed"]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]          # 16 hex digits are plenty to detect a change


def describe(adapter: Path, data_seed: int = 0) -> dict:
    rows = train_split(1500, seed=data_seed)                  # seed 0 is what sft_lora.py trained on
    examples = [messages(r["text"], LABELS[label_of(r)]) for r in rows]
    lora = json.loads((adapter / "adapter_config.json").read_text())
    args = json.loads((adapter / "training_args.json").read_text())
    return {
        "adapter": {"path": adapter.as_posix(),
                    "sha256": digest((adapter / "adapter_model.safetensors").read_bytes()),
                    "r": lora["r"], "lora_alpha": lora["lora_alpha"], "lora_dropout": lora["lora_dropout"],
                    "target_modules": sorted(lora["target_modules"])},
        "base_model": {"id": MODEL,                            # the commit the adapter was trained on
                       "revision": Path(try_to_load_from_cache(MODEL, "config.json")).parent.name},
        "data": {"source": "SetFit/TREC-QC train split, shuffled, first 1,500 rows",
                 "examples": len(examples), "sha256": digest(json.dumps(examples, sort_keys=True).encode())},
        "training": {"script": "sft_lora.py", "script_sha256": digest(Path("sft_lora.py").read_bytes()),
                     **{k: args[k] for k in KEPT_SETTINGS}},
        "environment": {"python": platform.python_version(),
                        **{p: version(p) for p in ("torch", "transformers", "trl", "peft", "datasets")}},
        "evaluation": json.loads((adapter / "eval.json").read_text()),
    }


if __name__ == "__main__":
    manifest = describe(ADAPTER)
    (ADAPTER / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    # A pipeline compares what it is about to ship with the manifest; here, the data with another shuffle
    stored = json.loads((ADAPTER / "manifest.json").read_text())
    for seed in (0, 1):
        current = describe(ADAPTER, data_seed=seed)
        differ = [section for section in stored if stored[section] != current[section]]
        print(f"data shuffled with seed {seed}: sections that differ from the manifest: {differ}")
```

Output from our run:

```text
{
  "adapter": {
    "path": "adapters/trec-1500",
    "sha256": "91e08379f62ae17e",
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": [
      "down_proj",
      "gate_proj",
      "k_proj",
      "o_proj",
      "q_proj",
      "up_proj",
      "v_proj"
    ]
  },
  "base_model": {
    "id": "Qwen/Qwen2.5-0.5B-Instruct",
    "revision": "7ae557604adf67be50417f59c2c2f167def9a775"
  },
  "data": {
    "source": "SetFit/TREC-QC train split, shuffled, first 1,500 rows",
    "examples": 1500,
    "sha256": "dabc221c95f6fe98"
  },
  "training": {
    "script": "sft_lora.py",
    "script_sha256": "12a96ca30c4778bb",
    "num_train_epochs": 3,
    "per_device_train_batch_size": 8,
    "learning_rate": 0.0002,
    "lr_scheduler_type": "cosine",
    "warmup_steps": 0.05,
    "weight_decay": 0.0,
    "assistant_only_loss": true,
    "max_length": 256,
    "bf16": false,
    "seed": 0
  },
  "environment": {
    "python": "3.13.7",
    "torch": "2.15.0+cpu",
    "transformers": "5.26.0",
    "trl": "1.19.0",
    "peft": "0.22.0",
    "datasets": "5.0.1"
  },
  "evaluation": {
    "test_set": "TREC test, 500 questions",
    "accuracy": 0.974
  }
}
data shuffled with seed 0: sections that differ from the manifest: []
data shuffled with seed 1: sections that differ from the manifest: ['data']
```

What the output shows:

- **Everything needed to audit the adapter fits on one page.** It records the adapter file's hash, its
  LoRA settings, the base model's exact commit and a hash of the 1,500 rendered training examples. It also
  keeps the settings that matter from `training_args.json` (which holds 135), the training script's hash,
  the library versions and the test result.
- **The commit pins the base model.** A Hub repository can change under the same name; a commit hash
  cannot. Serve the adapter on the base loaded with `revision=` set to that commit. Here the revision is
  read from the local cache after training. A production pipeline records it when training starts.
- **The data hash catches what a row count misses.** Shuffled with seed 1, the data is still 1,500 TREC
  questions from the same split, yet the check reports `['data']`: it is a different set of questions.
  Because the hash covers the rendered conversations, a changed system prompt or label name would change
  it too.
- **A manifest makes a rerun comparable, not identical.** The same data, code, settings and versions can
  still give slightly different weights on other hardware, because the order of floating-point operations
  differs. Compare reruns by their evaluation, with a paired test, not by the adapter's hash.

### 8. Serve

Choose the serving path of §8.14: a merged and quantized model, or the adapter on a shared base. Evaluate
the exact artifact that will be served. Then release in stages:

- **Shadow traffic:** the candidate answers real requests in parallel with the current system, and only
  the current system's answers reach users. Compare the two offline.
- **A canary:** a small share of users gets the candidate, with automatic rollback if error rates, latency
  or user signals get worse (Chapter 11).

Keep the previous model deployable until the new one has proven itself.

### 9. Monitor and retrain

Watch the input distribution and the output distribution: new topics, a shift in predicted classes, a
rise in low-confidence outputs. Sample production requests for labeling, especially the uncertain and
the disputed ones. They are the most valuable training examples and the best new test cases. Retrain on
a schedule or when monitoring shows drift. When the base model gets a new release, treat the move as a
new fine-tune: same data, full evaluation suite, the same release bar (Chapter 12).

### The chapter's runs, side by side

The table collects the chapter's results on the same 500 TREC test questions. Every row uses
Qwen2.5-0.5B-Instruct unless the first column names another model, and every time was measured on the
same laptop CPU. The prompt column gives the length of the instructions sent with every question.

| Approach | Section | Accuracy (95% CI) | Labelled examples | Training time | Prompt |
|---|---|---|---|---|---|
| Zero-shot instruction | §4.3, §8.10 | 0.560 (0.516–0.603) | none | none | 35 tokens |
| Best prompt: definitions and six examples | §4.3 | 0.656 (0.613–0.696) | 6 | none | 337 tokens |
| LoRA, 60 examples | §8.10 | 0.852 (0.818–0.880) | 60 | 3.8 min | 35 tokens |
| LoRA, 300 examples | §8.10 | 0.948 (0.925–0.964) | 300 | 22.8 min | 35 tokens |
| LoRA, 1,500 examples | §8.10 | 0.974 (0.956–0.985) | 1,500 | 100.6 min | 35 tokens |
| QLoRA: LoRA on an NF4 base, 300 examples | §8.7 | 0.954 (0.932–0.969) | 300 | 23.6 min | 35 tokens |
| LoRA 1,500 merged with a sentiment adapter (cat) | §8.13 | 0.976 | 1,500 + 500 sentiment | 24.5 min more | 35 tokens |
| LoRA 1,500 merged, int8 weights (622 MB) | §8.14 | 0.974 (0.956–0.985) | 1,500 | as above | 35 tokens |
| LoRA 1,500 merged, NF4 weights (452 MB) | §8.14 | 0.982 (0.966–0.991) | 1,500 | as above | 35 tokens |
| LoRA 1,500 merged, int4 weights (452 MB) | §8.14 | 0.490 (0.446–0.534) | 1,500 | as above | 35 tokens |
| Student on the teacher's labels: MiniLM embeddings + logistic regression | §8.9 | 0.620 (0.577–0.661) | none (5,452 teacher labels) | about an hour, to label | none |
| The same student on gold labels | §8.9 | 0.914 (0.886–0.936) | 5,452 | not timed | none |
| GRPO from the reward alone, SmolLM2-135M-Instruct | §8.11 | 0.906 (0.877–0.929) | none (a program checks the label) | 3 h 10 min, whole listing | six examples |

Four lessons from the table:

- **Data beat prompting on this task.** Sixty labelled examples took the model from 0.560 to 0.852,
  further than the best prompt reached with definitions and examples (0.656), and with a prompt a tenth as
  long.
- **The gains flatten.** From 300 to 1,500 examples, five times the data and over four times the training
  time bought 2.6 points.
- **How a model is compressed matters more than how much.** NF4 and int4 store the merged model in the
  same 452 MB. NF4 kept the accuracy (0.982); int4 lost half of it (0.490). Evaluate the exact artifact
  you will serve (§8.14).
- **The cheapest model to serve is a small classifier, if its labels are good.** The distilled student
  needs no language model at serving time. With gold labels it reached 0.914; with the teacher's labels it
  stopped near its teacher.

The GRPO row uses a model a quarter of the size and a different prompt, so compare it with the other
rows only loosely: what it shows is that a reward program alone took that model from 0.158 to 0.906.
§8.11's DPO run is not in the table, because it trained a different behavior (shorter replies), not the
classifier.

> [!TIP]
> **A one-page checklist for a fine-tuning project**
> - Release bar written down, with latency, cost and hardware constraints.
> - Baselines measured: zero-shot, best prompt, a classical model, a larger model if allowed.
> - Data deduplicated, leak-checked, split into train, validation and test; training set hashed.
> - Loss mask inspected; a tiny set overfitted.
> - Learning curve measured before more labeling.
> - Frozen evaluation suite passed, with paired tests against the current system.
> - Adapter stored with its manifest and a model card.
> - The served artifact evaluated; shadow traffic, then a canary; rollback ready.
> - Monitoring and a labeling queue for production samples.

> **Key takeaways**
> - Write down the metric and the release bar before training, with the latency, cost and hardware
>   constraints.
> - Pilot cheaply: inspect the loss mask and overfit a tiny set.
> - Store every adapter with a manifest (base model commit, data hash, settings, versions, results) and a
>   model card.
> - The manifest check flagged a reshuffled training set (`['data']`) that a row count would have missed.
> - Release with shadow traffic, then a canary, and keep the previous model deployable.

---

## Revision Sheet

**The mental model.** Fine-tuning changes behavior, not knowledge. Start from a prompted baseline and a
held-out evaluation, train the smallest thing that can carry the behavior (a LoRA adapter, on clean
data, with the serving template), and judge it by paired tests against that baseline. Then check what
else it changed, and evaluate the exact artifact you will serve.

**Decision rules.**

| If… | Then… | See |
|---|---|---|
| Better prompting reaches the target | Ship the prompt | §8.1 |
| The gap is facts that change, need citing or need per-user access control | RAG, not fine-tuning | §8.1, §8.15 |
| The task is classification or routing | Try embeddings plus a linear classifier first | §8.2, §8.9 |
| Weights, gradients and optimizer state do not fit | LoRA; if the frozen base still does not fit, QLoRA | §8.4–8.7 |
| You train a chat model | The serving template and system prompt; assistant-only loss with the end-of-turn token inside the mask | §8.3 |
| You have no labels but a stronger model | Distill: the teacher labels real inputs; check it on a gold sample | §8.9 |
| The quality is easier to judge than to demonstrate | DPO on on-policy pairs that differ in what you want | §8.11 |
| A program can check correctness | GRPO, after checking that the starting model sometimes succeeds | §8.11 |
| One fine-tune, lowest latency | Merge into a 16-bit base, quantize, evaluate the result | §8.13, §8.14 |
| Many fine-tunes on one base | Serve the adapters per request | §8.14 |

**Numbers worth remembering** (Qwen2.5-0.5B on TREC's 500 test questions, a laptop CPU).

- Prompting: 56.0% zero-shot; 65.6% with the best prompt, 337 tokens long (Chapter 4).
- LoRA with the 35-token instruction: 85.2% after 60 examples, 94.8% after 300, 97.4% after 1,500, in
  3.8 to 100.6 minutes of training (§8.10).
- Rank 16 on every linear layer trains 8.8 million of 494 million parameters; optimizer state 67 MB
  against 3,769 MB for full fine-tuning, peak memory 4.5 GB against 8.4 GB (§8.4, §8.6).
- Full mixed-precision training needs 16 bytes per parameter: about 112 GB for a 7B model before
  activations (§8.4).
- At the same 4 bits, NF4 added 1.9 to the perplexity and int4 4.5; on the fine-tuned task, NF4 scored
  0.982 and int4 0.490 (§8.7, §8.14).
- The adapter lost nothing to a reworded instruction (0.976) but fell to 0.656 with none (§8.12).
- A student trained on the teacher's labels scored 0.620 against the teacher's 0.656; on gold labels,
  0.914 (§8.9).
- DPO cut replies from 64.9 to 10.0 words with no instruction, and content went with them (§8.11).
- GRPO from the instruction alone: every group earned the same reward and an earlier run learned nothing;
  with six worked examples, a 0-or-1 reward took test accuracy from 0.158 to 0.906 (§8.11).

**The mistakes that cost the most.**

1. Fine-tuning to add facts (§8.1, §8.15).
2. Training and serving with different templates or system prompts (§8.3).
3. Test examples in the training set (§8.8).
4. A full fine-tuning learning rate copied to LoRA (§8.3, §8.10).
5. Trusting the training loss instead of a held-out evaluation against a baseline (§8.10).
6. Evaluating the 16-bit model and shipping the 4-bit one (§8.14).
7. Running GRPO on prompts the model always fails or always solves (§8.11).

**Test yourself.**

1. A team wants to fine-tune its assistant on the company wiki so that it "knows" the policies. What do
   you recommend, and why? (§8.1, §8.15)
2. Estimate the memory needed to fine-tune a 7B model fully with AdamW in mixed precision, then with
   LoRA and with QLoRA. (§8.4, §8.7)
3. Why does LoRA start $B$ at zero, and what does the factor $\alpha/r$ do? (§8.6)
4. Your adapter scores 97% with its training instruction and 66% without it. What does that tell you,
   and what do you do when serving it? (§8.12)
5. A GRPO run logs `frac_reward_zero_std` at 100% at every step. What is happening, and how do you fix
   it? (§8.11)
6. Why did int4 break the fine-tuned model when NF4, with the same number of bits, did not? (§8.7,
   §8.14)

---

## 8.17 Hands-On Labs

All labs run on a laptop CPU with this chapter's scripts and the packages listed at the start of the
chapter.
Runtimes are for a recent laptop CPU and vary with the machine; start with the smallest settings and
measure seconds per step before launching a long run. Lab 8.5 has an optional part that calls a hosted
model. It states how to estimate the cost first; set a spending limit in the provider's console before
running it. Lab 8.4 has an optional GPU part, for which a free notebook GPU is enough.

### Lab 8.1 — LoRA variants from scratch (60–90 minutes)

**Goal:** understand the LoRA variants of §8.6 by implementing them and checking them against PEFT.

1. Extend the `LoRALinear` class of §8.6 with a `rslora` flag that scales by $\alpha/\sqrt{r}$ instead of
   $\alpha/r$. Repeat the rank experiment of the listing with ranks 2, 8 and 64 at a fixed learning rate,
   with both scalings, and plot the loss curves.
2. Add a DoRA option: split the adapted weight into a magnitude vector and a direction, and train the
   magnitude separately (Liu et al., 2024). Check it with `gradcheck` as in the listing.
3. Build the same layer with PEFT (`LoraConfig(use_rslora=True)` and `use_dora=True` on a model containing
   one `nn.Linear`), copy your weights into it, and confirm that the outputs match to within $10^{-6}$.
4. Verify that `merged()` gives the same outputs as the unmerged layer for each variant.

**Deliverable:** the extended class, the plots, and a paragraph on what each scaling did to the
high-rank runs.

### Lab 8.2 — A fine-tuned classifier, end to end (3–4 hours, plus about two hours of runtime)

**Goal:** take a classification task of your own through the lifecycle of §8.16.

1. Choose a task with at least 2,000 labeled examples and 5–20 classes: support tickets, the dataset of
   Lab 4.1, or a public dataset such as `banking77`. Write the release bar first (§8.16, step 1).
2. Measure the baselines: zero-shot and few-shot prompts on Qwen2.5-0.5B-Instruct with label scoring
   (`trec.py`'s `label_scores`), and a logistic regression on sentence embeddings (§8.9).
3. Clean and split the data with the checks of `data_prep.py`, and hash the training set.
4. Run the pilot checks: print the loss mask of three examples, and overfit 30 examples.
5. Train LoRA adapters on 100, 500 and all examples, and plot accuracy with confidence intervals against
   the number of examples.
6. Run the evaluation suite of §8.12 on the best adapter, with paired tests against both baselines.
7. Write the manifest with `manifest.py` adapted to your task, and a one-page model card.

**Deliverable:** the learning curve, the evaluation report, the manifest and the model card, with a
recommendation: prompt, classical model or fine-tune.

### Lab 8.3 — Templates and loss masks (60–90 minutes, plus about an hour of runtime)

**Goal:** see the two most common silent failures of SFT with your own eyes.

1. With `loss_mask.py`, print the trained tokens for a two-turn conversation. Confirm that both assistant
   turns and their end-of-turn tokens are trained and nothing else is.
2. Train two adapters on 300 TREC examples, with and without `assistant_only_loss`, and compare test
   accuracy and the training loss curves.
3. Template mismatch: evaluate the 300-example adapter with a prompt built by hand in a different format
   (plain `Question: ... Answer:` text, no chat template). Measure the accuracy drop.
4. Remove the end-of-turn token from the training examples' replies, train again, and generate freely with
   `max_new_tokens=30`. Describe what the model does after the label.

**Deliverable:** a table of the four runs, and the generated outputs of step 4.

### Lab 8.4 — Quantization error and block size (60 minutes, plus about an hour of runtime)

**Goal:** measure how 4-bit formats trade memory for quality.

1. With `nf4.py`, quantize SmolLM2-135M's projections with NF4 and int4 at block sizes 32, 64, 128, 256
   and one scale per row. Measure WikiText-2 perplexity for each.
2. Compute the bits per weight of each configuration, with float32 scales and with 8-bit double-quantized
   scales, and plot perplexity against bits per weight.
3. Repeat step 1 with the 1,500-example TREC model merged, measuring TREC accuracy instead of perplexity.
   Does the task survive at the block size that keeps perplexity acceptable?
4. Optional, GPU: load the same model with `bitsandbytes` NF4 (§8.7) and compare its perplexity with your
   simulation.

**Deliverable:** the two plots and a recommended configuration with its memory per billion parameters.

### Lab 8.5 — Distillation from a stronger teacher (2 hours, plus runtime)

**Goal:** turn an expensive model into a cheap one and measure what is lost.

1. Take 2,000 unlabeled inputs for the task of Lab 8.2 (hide the labels) and a gold test set of 300.
2. Label the inputs with the best prompt of Lab 8.2 on Qwen2.5-0.5B, recording a confidence for each label
   (the softmax over the label scores).
3. Optional, hosted teacher: label the same inputs with a hosted model through Chapter 7's provider layer,
   with structured output so that every label parses (§4.5). First count the tokens of one request,
   multiply by 2,000, and price it from the provider's current price list. Use the batch API if the
   provider has one (§11.17).
4. Train the logistic-regression student and a LoRA student on each teacher's labels: all, and only the
   confident half.
5. Report teacher and student accuracy on the gold set, their agreement, and the cost per 1,000 requests
   of each at serving time. Then route the student's least confident 10% to the teacher and report the
   combined accuracy.

**Deliverable:** the comparison table and a routing threshold recommendation.

### Lab 8.6 — DPO for a behavior, and its side effects (90 minutes, plus about an hour of runtime)

**Goal:** change a behavior with DPO and check what else changed.

1. Choose a behavior: concise answers as in §8.11, answers that end with a question to the user, or
   replies that avoid a list of words.
2. Build 300 on-policy pairs with `dpo_concise.py`'s method: the chosen reply sampled with an instruction,
   the rejected one without.
3. Train with $\beta$ = 0.05, 0.1 and 0.5. For each, measure the target behavior on 100 held-out prompts,
   the share of replies cut off at the token limit, and five-shot MMLU accuracy as in §8.12.
4. Read 20 replies from each run, and note any reply that satisfies the behavior in a degenerate way.

**Deliverable:** a table of the three runs and examples of degenerate replies, if any.

### Lab 8.7 — GRPO with a verifiable reward (2 hours, plus runtime: hours on a CPU, far less on a GPU)

**Goal:** see when reinforcement learning from a program's reward works, and when it has nothing to learn
from.

**Runtime.** §8.11's run took about 72 seconds per step on a laptop CPU, with replies of about two
tokens. Worked math replies run to a hundred tokens or more, so each step takes far longer: use a GPU if
you have one, or reduce the problems and steps and say so in the deliverable.

1. Take 500 GSM8K training problems and SmolLM2-360M-Instruct. Measure its accuracy on 200 test problems
   with greedy decoding, extracting the last number of the reply.
2. Write two reward functions: correctness of the final number, and a format reward for ending with
   `Answer: <number>`. Train GRPO with each, and with their sum.
3. Log `frac_reward_zero_std` and the mean reward. Explain the curves using §8.11: which problems give the
   model a learning signal?
4. Read samples at the start, middle and end of training, and look for reward hacking: replies that earn
   the format reward without solving the problem.

**Deliverable:** the curves, before-and-after accuracy with a paired test, and the examples.

### Lab 8.8 — Serving several fine-tunes from one base (90 minutes)

**Goal:** serve two adapters and the base model from one process, and evaluate what is served.

1. Build a FastAPI service (Chapter 4, Lab 4.2) that loads Qwen2.5-0.5B-Instruct once and the TREC and
   SST-2 adapters of §8.13 with `PeftModel.from_pretrained` and `load_adapter`.
2. Route each request by its `model` field. Do not call `set_adapter` per request: it changes state that
   concurrent requests share. Pass `adapter_names` to `generate` instead, one name per row of the batch,
   with `"__base__"` for the base model; PEFT then applies the right adapter to each row.
3. Send a mixed batch of 32 requests for the three models, and check every answer against the same request
   sent alone.
4. Merge the TREC adapter, save it, and measure the latency of one request on the merged model and through
   the adapter service.
5. Optional: convert the merged model to GGUF and serve it with `llama-server` (§8.14), then re-run the
   TREC evaluation against that endpoint.

**Deliverable:** the service, the consistency check, the latency comparison and, if done, the accuracy
of the GGUF model.

---

## 8.18 Knowledge Checkpoint

Answer each question before expanding the solution.

<details>
<summary><strong>1.</strong> What does fine-tuning change well, and what does it change poorly?</summary>

Fine-tuning changes **behavior** well: an output format, a style, a decision boundary, a skill that a few
examples in the prompt cannot teach, or the ability to do a job with a smaller model. It adds **facts**
poorly: new knowledge is learned slowly, can raise hallucination, cannot be cited, cannot be filtered per
user, and goes stale. Knowledge belongs in retrieval (§8.1, §8.15).
</details>

<details>
<summary><strong>2.</strong> What does supervised fine-tuning optimize, and what is a loss mask?</summary>

SFT minimizes the cross-entropy of the next token on demonstration conversations, the same objective as
pretraining on different data. A **loss mask** restricts the loss to the tokens the model should learn
to produce, usually the assistant replies, so that the model is not trained to generate system prompts
and user turns. The end-of-turn token belongs to the reply and must be trained, or the fine-tuned model
does not learn when to stop (§8.3).
</details>

<details>
<summary><strong>3.</strong> Why must the chat template be the same at training and serving time?</summary>

The model learns the task conditioned on the exact token sequence of the template: role markers,
special tokens, the default system prompt and spacing. A different template at serving time is an input
distribution the model never saw, and the fine-tuned behavior weakens or disappears without any error.
Use the tokenizer's `apply_chat_template` in both places, and store the template with the model (§8.3,
§8.14).
</details>

<details>
<summary><strong>4.</strong> How much memory does full fine-tuning of a 7B model with AdamW in mixed precision need, before
activations?</summary>

About 16 bytes per parameter: 2 for bf16 weights, 2 for gradients, 4 for float32 master weights and 8
for Adam's two moments. That is about 112 GB, more than one 80 GB GPU, before activations, which grow
with batch size and sequence length (§8.4).
</details>

<details>
<summary><strong>5.</strong> Compare data parallelism (DDP) with fully sharded data parallelism (FSDP or ZeRO-3).</summary>

**DDP** gives every device a full copy of the model, gradients and optimizer state. Each device processes
a different part of the batch, and the gradients are averaged with an all-reduce after the backward pass.
Memory per device does not shrink. **FSDP** shards the parameters, gradients and optimizer state across
devices. Each layer's full parameters are gathered just before they are needed and freed afterward, and
gradients are reduce-scattered to their owners. Memory per device falls roughly with the number of
devices, at the cost of more communication. Both give the same updates as one device with the whole
batch, as the listing of §8.4 confirmed.
</details>

<details>
<summary><strong>6.</strong> Why does LoRA work, and how many parameters does it train for one 4,096 × 4,096 matrix at rank 16?
</summary>

The weight changes that fine-tuning needs have a low **intrinsic rank**: a small update in a few
directions is enough to adapt a pretrained model to a task. LoRA writes the update as $\Delta W = BA$
with $B$ of shape $d \times r$ and $A$ of shape $r \times d$, and trains only those. At rank 16 that is
$2 \times 4096 \times 16 = 131{,}072$ parameters instead of about 16.8 million, under 1% (§8.6).
</details>

<details>
<summary><strong>7.</strong> Why is $B$ initialized to zero, and what does $\alpha / r$ do?</summary>

With $B = 0$, the update $BA$ is zero, so training starts exactly from the pretrained model. $A$ is random
so that the gradients of $B$ are not zero. The scale $\alpha / r$ keeps the size of the update roughly
independent of the rank, so that a learning rate tuned at one rank still works at another. rsLoRA scales
by $\alpha / \sqrt{r}$ instead, which keeps high ranks from learning too slowly (§8.6).
</details>

<details>
<summary><strong>8.</strong> How do you choose LoRA's target modules, rank and learning rate?</summary>

Target all linear layers (`target_modules="all-linear"`): adapting the MLPs as well as attention usually
helps more than raising the rank. Ranks of 8 to 64 cover most tasks; data quality matters more than the
rank. LoRA needs a learning rate about ten times that of full fine-tuning, typically 1e-4 to 2e-4 with
$\alpha = 2r$. Choose with a validation set, learning rate first (§8.6, §8.10).
</details>

<details>
<summary><strong>9.</strong> What makes QLoRA fit a large model on one GPU, and how many bits per weight does NF4 with double
quantization use?</summary>

The frozen base is stored in 4-bit NF4 and dequantized block by block inside each matrix multiplication;
only the 16-bit adapter is trained, so the base needs no gradients or optimizer state. Paged optimizers
absorb memory spikes. Per weight: 4 bits, plus a 32-bit scale per 64 weights (0.5 bits). Double
quantization stores the scales in 8 bits with one 32-bit scale per 256 of them: $4 + 8/64 + 32/(64 \cdot
256) \approx 4.127$ bits (§8.7).
</details>

<details>
<summary><strong>10.</strong> Why are NF4's levels placed at quantiles of the normal distribution?</summary>

Pretrained weights in a block are roughly normally distributed: most are near zero, few are in the tails.
Evenly spaced levels waste resolution in the tails and are too coarse near zero. Levels at equal-
probability quantiles are each used about equally often, which lowers the average rounding error for the
same 4 bits (§8.7).
</details>

<details>
<summary><strong>11.</strong> Name the checks a fine-tuning dataset needs before training.</summary>

Exact and near-duplicate removal, conflicting labels for the same input, leaks between training and test
data (including near duplicates), lengths under the chat template against `max_length`, class or task
balance, and a manual read of a sample. New special tokens need trained embeddings; a token added
without training data keeps an untrained row (§8.8).
</details>

<details>
<summary><strong>12.</strong> Why is labeling real inputs with a teacher safer than generating inputs with it?</summary>

Labeled real inputs come from the true distribution; only the labels are synthetic, and they can be
checked against a gold sample. Generated inputs drift toward what the teacher finds typical and lose the
rare, strange cases that production traffic contains. Repeated training on model output narrows the
distribution further, tails first. Either way, filter by teacher confidence or agreement, keep the
evaluation data out, and check the provider's terms (§8.9).
</details>

<details>
<summary><strong>13.</strong> What data do SFT, DPO and GRPO each need?</summary>

**SFT** needs demonstrations: the right output for each input. **DPO** needs pairs of a preferred and a
rejected reply to the same prompt, ideally sampled from the model being trained. **GRPO** needs prompts
and a reward function, often a program that checks correctness; the model generates its own samples.
With a LoRA adapter, DPO's reference model costs no extra memory: it is the base with the adapter turned
off (§8.11).
</details>

<details>
<summary><strong>14.</strong> Why does a GRPO group in which every completion gets the same reward teach nothing?</summary>

Each completion's advantage is its reward minus the group's mean reward. If all rewards are equal, every
advantage is zero, and so is the gradient. Prompts the model always fails or always solves give no
signal, so GRPO needs a starting model that solves some prompts some of the time. TRL's
`frac_reward_zero_std` reports the share of such groups (§8.11).
</details>

<details>
<summary><strong>15.</strong> What four questions should the evaluation of a fine-tuned model answer?</summary>

Did the target metric improve beyond noise, with a confidence interval and a paired test against the
baseline? Does it hold up when the prompt or the input distribution changes? What did it break among the
capabilities the application still needs? Is it still safe, given that fine-tuning can erode safety
behavior even on benign data (§8.12)?
</details>

<details>
<summary><strong>16.</strong> PEFT's `linear` combination of two LoRA adapters is approximate, but `cat` is exact. Why?</summary>

`cat` stacks the adapters' factors, so the product is exactly $B_1 A_1 + B_2 A_2$, at the combined rank.
`linear` adds the factors first, and $(B_1 + B_2)(A_1 + A_2)$ also contains the cross terms $B_1 A_2$ and
$B_2 A_1$, which neither adapter learned. `svd` computes the exact sum and truncates it to one rank, an
approximation of a different kind (§8.13).
</details>

<details>
<summary><strong>17.</strong> When do you merge an adapter into its base, and when do you serve adapters separately?</summary>

Merge for one fine-tune served with the lowest latency, or for engines and formats without adapter
support, such as GGUF. Serve adapters on a shared base when one deployment serves several fine-tunes:
per customer, per task or per experiment arm. In both cases, evaluate the exact artifact that is served,
including its quantization (§8.13, §8.14).
</details>

<details>
<summary><strong>18.</strong> What goes into a fine-tuned model's manifest, and why?</summary>

The base model's exact revision, a hash of the training data, every training setting, the code version,
the library versions and the evaluation results. Together they make the model reproducible and
auditable. A deployment pipeline can recompute them and refuse an artifact whose data, base or settings
differ from what was evaluated (§8.16).
</details>

---

## 8.19 Interview Questions

These are representative questions of the kind asked in GenAI engineering interviews, with model
answers. The full question bank is in [Interview Preparation](Interview_Preparation/README.md).

**Q1. When would you fine-tune a model instead of improving the prompt or adding retrieval?** *(Easy)*
When the gap is behavior rather than knowledge, prompting has been tried seriously, and there is data to
train and evaluate on. Typical cases: a strict output format or style, a classification boundary that
examples in the prompt do not convey, a domain's way of writing, or a task that must run on a smaller,
cheaper or local model. Missing or changing facts call for retrieval instead, because fine-tuned facts
cannot be updated quickly, cited, or filtered per user (§8.1, §8.15).
*Follow-up:* What do you need before training? (A baseline from prompting, an evaluation set, and enough
clean examples, usually hundreds or more.)

**Q2. Explain LoRA. Why does it work, and which settings matter?** *(Medium)*
LoRA freezes the pretrained weights and learns a low-rank update for selected matrices: $W x +
\frac{\alpha}{r} B A x$, with $A$ of shape $r \times d_{in}$ and $B$ of shape $d_{out} \times r$. $B$
starts at zero, so training starts from the pretrained model. It works because fine-tuning updates have
low intrinsic rank. It trains well under 1% of the parameters, needs no gradients or optimizer state for
the frozen weights, and produces adapters of megabytes that can be merged into the base for free
inference. The settings that matter are the learning rate (about 1e-4 to 2e-4), the target modules (all
linear layers), the rank (8 to 64) and $\alpha$ (often $2r$) (§8.6).
*Follow-ups:* Why initialize $B$ and not $A$ to zero? (If both were zero, neither would get a gradient.)
Does LoRA add inference latency? (Not after merging; unmerged, the extra small matrix multiplications add
a
little.)

**Q3. Full fine-tuning, LoRA or QLoRA: how do you choose?** *(Medium)*
Start with LoRA: it comes close to full fine-tuning on many tasks at a fraction of the memory, and it
forgets less of what the base model knew. On large changes, such as training on a new domain like code
or math, full fine-tuning learns more (Biderman et al., 2024). Use QLoRA when
the 16-bit base does not fit the GPU you have; the 4-bit base costs some speed and a little quality.
Consider full fine-tuning when the change is large, such as continued pretraining on a new domain or
language, or when LoRA demonstrably falls short on your evaluation and the compute is available
(§8.4–8.7).
*Follow-up:* What does QLoRA give up? (Speed, because weights are dequantized in every matrix
multiplication, and a small amount of quality from the 4-bit base.)

**Q4. Estimate the memory to fine-tune a 7B model and a 70B model with full fine-tuning, LoRA and
QLoRA.** *(Medium)*
Full fine-tuning with AdamW in mixed precision needs about 16 bytes per parameter before activations:
about 112 GB for 7B, which needs several GPUs or sharding, and about 1.1 TB for 70B, which needs a sharded
cluster. LoRA keeps a frozen bf16 base at 2 bytes per parameter, 14 GB and 140 GB, plus a small adapter
with its optimizer state. QLoRA stores the base at about 4.1 bits per parameter: about 3.6 GB for 7B
and 36 GB for 70B, which fits a single 48 GB GPU. Activations come on top in every case and depend on
batch size and sequence length; activation checkpointing reduces them (§8.4, §8.7).
*Follow-up:* What else can cut activation memory? (Smaller micro-batches with gradient accumulation,
shorter sequences, FlashAttention.)

**Q5. Your fine-tuned model scores well offline, but users report it is worse than the old one. What
do you check?** *(Medium)*
First, whether production inputs match the evaluation set: different phrasing, new topics, longer
inputs. Second, whether the served prompt matches the training format: chat template, system prompt,
special tokens. Third, whether the served artifact is the evaluated one: same base revision, adapter,
quantization and decoding settings. Fourth, regressions outside the target task, such as general
instruction following or refusals, that the offline suite did not measure. Finally, leakage: test data
that overlapped the training set would inflate the offline score (§8.8, §8.12, §8.14).
*Follow-up:* How do you prevent this next time? (Shadow traffic and a canary before full release, and an
evaluation set that includes sampled production inputs.)

**Q6. How do you build a fine-tuning dataset?** *(Medium)*
Start from real inputs: logs, tickets, documents. Get outputs from experts, from an existing system's
accepted answers, or from a stronger model checked against a gold sample. Then deduplicate (exact and
near), resolve conflicting labels, check for leaks into the test set, check lengths under the chat
template, balance the classes or tasks, and read a random sample. Format every example with the same
template the model will be served with, and hash the final set so that the model's manifest can name
it (§8.8, §8.9, §8.16).
*Follow-up:* Quality or quantity? (Quality first: LIMA tuned a 65B model on 1,000 curated examples.
Measure a learning curve to see whether more data still helps.)

**Q7. What is catastrophic forgetting, and how do you limit it?** *(Medium)*
Fine-tuning on a narrow task can degrade capabilities the model had, such as general knowledge,
instruction following or safety behavior. Limit it with parameter-efficient methods, which change less
(LoRA learns less and forgets less), with fewer epochs and lower learning rates, and by mixing general
instruction data into the training set. Then measure it: evaluate the capabilities the application
still needs before and after training (§8.2, §8.12).
*Follow-up:* Can a benign fine-tune reduce safety? (Yes; Qi et al. (2023) showed it. Re-run the safety
evaluations on every fine-tune.)

**Q8. Explain DPO and how it differs from RLHF with PPO.** *(Hard)*
RLHF with PPO trains a reward model on human preferences, then optimizes the policy against it with
reinforcement learning and a KL penalty to a reference model. That takes four models in memory and is
notoriously sensitive to settings. DPO shows that the optimal policy for that objective can be found
directly from the preference pairs with a classification-style loss on the log-probability ratios of
the chosen and rejected replies against a frozen reference. No reward model, no sampling during
training. $\beta$ controls how far the policy may move from the reference (§8.11, §3.7).
*Follow-ups:* What can go wrong? (Length bias in the pairs teaches length; off-policy pairs from another
model work less well than the model's own samples.) What is KTO? (Learning from single replies marked
good or bad, without pairs.)

**Q9. When would you use GRPO, and what can go wrong?** *(Hard)*
When correctness can be checked by a program, such as math answers, unit tests, SQL results or format
validity, and the model already succeeds sometimes. GRPO samples a group of completions per prompt,
scores them, and pushes up those above the group mean; no value model is needed. What goes wrong:
prompts that are always or never solved give zero advantage and no signal; rewards that check form but
not substance get hacked; and long training can collapse the diversity of outputs. Watch the share of
groups with zero reward variance, and read samples during training (§8.11).
*Follow-up:* Why does the starting model matter so much? (GRPO can only reinforce what the model already
produces sometimes.)

**Q10. A classifier calls a frontier model millions of times a day. How would you cut its cost?**
*(Medium)*
Distill it. Label a large sample of real traffic with the frontier model, using structured output so
every label parses. Measure the teacher against a human gold set. Train a small model on the labels: a
classifier on embeddings or a LoRA fine-tune of a small LLM. Evaluate the student against the gold set
and the teacher with paired tests. Then deploy it with a confidence threshold: the student answers the
confident cases, and the rest go to the frontier model. Keep labeling a sample of traffic to detect
drift (§8.9).
*Follow-ups:* What do you check before distilling from an API? (The provider's terms on training with its
outputs.) How do you choose the threshold? (On a validation set, trading the escalation rate against
accuracy.)

**Q11. Design a system that serves fine-tuned models for 100 enterprise customers.** *(Hard)*
One LoRA adapter per customer on a shared base model, served by an engine with multi-adapter support
(vLLM or similar, in the line of S-LoRA): requests for different adapters are batched together on one
copy of the base. Adapters live in a registry with their manifests and evaluation results. The server
keeps the active ones in GPU memory, evicts the least recently used, and loads the rest from host memory
or storage on demand, so cold-start latency for rarely used adapters needs a budget. Each customer's
data trains only that customer's adapter, and each adapter passes that customer's evaluation suite
before release. A base-model upgrade means retraining and re-evaluating all adapters, so it is scheduled
like a migration (§8.13, §8.14, §8.16).
*Follow-ups:* How do you isolate customers? (Separate training data and adapters, adapter selection from
the authenticated tenant, never from the request body.) When would a customer get a dedicated
deployment? (A merged model for strict latency or isolation requirements.)

**Q12. How do you evaluate a fine-tuned model before release?** *(Medium)*
With a frozen suite that every candidate runs: the target metric on a held-out test set with confidence
intervals and a paired test against the current system; robustness to reworded prompts and inputs from
outside the training distribution; the general capabilities the application relies on; and the safety
evaluations. Look at the questions that flipped from right to wrong, not only the totals. Release only
if it beats the current model on the target and stays within agreed limits elsewhere, and evaluate the
quantized, served artifact (§8.12).
*Follow-up:* Why paired tests? (Both models answer the same questions, so the comparison removes the
variance of question difficulty and detects smaller differences.)

**Q13. How would you fine-tune a 70B model when you have a cluster of GPUs?** *(Hard)*
Shard parameters, gradients and optimizer state with FSDP or DeepSpeed ZeRO-3 across the GPUs, in bf16
with activation checkpointing. Within a node, tensor parallelism can split each layer's matrices across
the GPUs, which cuts the memory per GPU further. Use full fine-tuning only if LoRA falls short; LoRA on a
sharded
or 4-bit base needs far fewer GPUs. Save checkpoints regularly, because long runs on many GPUs get
interrupted. Track throughput in tokens per second and the loss on a validation set. Keep the data
pipeline from starving the GPUs (§8.4).
*Follow-up:* What changes with more GPUs? (Communication grows; larger batches may need a retuned
learning rate.)

**Q14. What is a chat template, and how does it break fine-tunes?** *(Easy)*
The chat template turns a list of messages into the exact token sequence the model was trained on, with
role markers, special tokens and sometimes a default system prompt. A fine-tune learns its task in that
format. Training with one template and serving with another, building prompts by hand, or not training
the end-of-turn token produce models that ignore the fine-tune or never stop generating (§8.3).
*Follow-up:* How do you prevent it? (Use `apply_chat_template` everywhere and store the template with
the model.)

**Q15. In a RAG system, should you fine-tune the embedding model, the reranker or the generator?**
*(Medium)*
Fix the stage that fails, which the evaluation of Chapter 6 identifies. If the gold passages are not
retrieved, fine-tune the embedding model on your queries and documents with mined hard negatives; it is
small and cheap to train. If they are retrieved but ranked low, fine-tune or replace the reranker. If
they reach the prompt but the answers ignore or misread them, fine-tune the generator on questions with
retrieved passages, including distractors, as in RAFT (§8.15).
*Follow-up:* Which is cheapest? (Usually the embedding model or the reranker; both are small, and their
evaluation is a retrieval metric that is cheap to compute.)

**Q16. How do you decide between many-shot prompting and fine-tuning?** *(Medium)*
Many-shot prompting needs no training, changes immediately, and works with hosted models, but every
request pays for the examples in tokens and latency; caching reduces that cost. Fine-tuning pays once,
then serves with a short prompt and possibly a smaller model. Prefer prompting for low volume, changing
tasks or few examples. Prefer fine-tuning for stable, high-volume tasks, or when the task must run on a
small model. Measure both on the same test set (§8.15).
*Follow-up:* Does adding examples always help? (No. Small models gain little from long prompts, and the
choice of examples matters: in Chapter 4, three draws of six examples scored from 59.4% to 61.8%.)

**Q17. A new version of your base model is released. What happens to your fine-tunes?** *(Medium)*
Adapters do not transfer between base models; their updates are tied to the weights they were trained
on. Evaluate the new base with your best prompt first. It may close the gap without a fine-tune. If not,
retrain on the same data with the same pipeline, run the full evaluation suite, and compare with the
current production model using paired tests. The manifest of each model records which base revision it
needs, so the deployment pipeline refuses mismatches (§8.16).
*Follow-up:* What makes this cheap? (Versioned data, a training script and settings in the manifest, and
an automated evaluation suite.)

**Q18. What is model merging, and when would you use it?** *(Medium)*
Two things. Merging an adapter into its base computes $W + \frac{\alpha}{r}BA$ once, so inference costs
the same as the base model; use it to serve a single fine-tune or to export to formats without adapter
support. Merging several fine-tunes combines their weight changes, with task arithmetic, TIES or DARE,
hoping for one model that does all the tasks. That requires evaluating every task involved, because the
changes interfere (§8.13).
*Follow-up:* Why might a merge of two adapters lose one task? (Interference: the updates overlap in the
same weights, and approximate combinations add cross terms neither adapter learned.)

---

## 8.20 Exercises

1. **Memory by formula.** Write a function that estimates the training memory of a decoder model from its
   configuration: weights, gradients and optimizer state for full fine-tuning, LoRA and QLoRA, plus
   activations for a given batch size and sequence length, with and without activation checkpointing.
   Check its prediction for Qwen2.5-0.5B against the peak that `full_vs_lora.py` measured, and explain the
   difference (§8.4).
2. **Ranks and targets.** Train TREC adapters on 300 examples with ranks 4, 16 and 64, and with targets
   limited to `q_proj` and `v_proj` against `all-linear`. Report accuracy with confidence intervals and
   the trainable parameters of each. Which choice mattered more (§8.6)?
3. **A learning rate sweep.** Repeat the 300-example run of §8.10 with learning rates 2e-5, 1e-4, 2e-4 and
   1e-3, choosing on a validation split of 500 training questions that are not used for training. Then
   evaluate only the chosen setting on the test set. Why must the choice not be made on the test set
   (§8.10, §8.12)?
4. **Epochs and overfitting.** Train on 300 examples for 1, 3, 6 and 10 epochs, logging validation
   accuracy after each epoch. Where does validation accuracy peak, and how far is the training loss from
   zero there (§8.10)?
5. **Packing.** Train the 1,500-example adapter with `packing=True` and compare steps, time and accuracy
   with the unpacked run. Confirm from TRL's collator output that the position ids restart at each packed
   example (§8.3).
6. **Generation as the evaluator.** `trec.py` scores labels by their first-token probability. Evaluate the
   1,500-example adapter by greedy generation instead, parsing the first word, and count the replies that
   are not a valid label. When would you prefer each method in production (§8.10)?
7. **Calibration after fine-tuning.** Compute the expected calibration error of the zero-shot model and
   the 1,500-example adapter from the softmax over the six label scores, and draw reliability diagrams.
   Did fine-tuning make the model's confidence more trustworthy (§1.5, §8.12)?
8. **Rationales.** Distill with rationales: have the teacher prompt produce a one-sentence reason before
   each label, fine-tune a LoRA student on reason plus label, and compare it with a student trained on
   labels alone on 300 examples (§8.9).
9. **A reward that checks too little.** In `grpo_trec.py`, replace the reward with one that pays 1 for any
   valid label, right or wrong. Predict what the model will learn, train it, and compare its predicted
   label distribution with the gold distribution (§8.11).
10. **DPO's length bias.** In `dpo_concise.py`, swap chosen and rejected so that DPO prefers the longer
    reply. Measure the length change, and check whether the content of the longer replies improved or only
    grew (§8.11).
11. **TIES by hand.** Implement TIES merging for two LoRA updates on one weight matrix: trim each $\Delta
    W$ to its top 20% of entries by magnitude, elect a sign per entry, and average the agreeing entries.
    Compare the result with PEFT's `ties` combination on the same adapters (§8.13).
12. **A manifest gate.** Extend `manifest.py` into a command-line check that a deployment script runs
    before serving an adapter. It should fail with a clear message when the base model revision, the
    library major versions or the adapter hash differ from the manifest (§8.16).

---

## 8.21 References and Further Reading

**When to fine-tune, and what it can teach**
- Ovadia et al., *Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs* (2023):
  https://arxiv.org/abs/2312.05934
- Gekhman et al., *Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?* (2024):
  https://arxiv.org/abs/2405.05904
- Zhang et al., *RAFT: Adapting Language Model to Domain Specific RAG* (2024):
  https://arxiv.org/abs/2403.10131
- Agarwal et al., *Many-Shot In-Context Learning* (2024): https://arxiv.org/abs/2404.11018
- Bertsch et al., *In-Context Learning with Long-Context Models: An In-Depth Exploration* (2025):
  https://arxiv.org/abs/2405.00200

**Instruction tuning, forgetting and safety**
- Ouyang et al., *Training Language Models to Follow Instructions with Human Feedback* (2022):
  https://arxiv.org/abs/2203.02155
- Zhou et al., *LIMA: Less Is More for Alignment* (2023): https://arxiv.org/abs/2305.11206
- Qi et al., *Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!*
  (2023): https://arxiv.org/abs/2310.03693
- Biderman et al., *LoRA Learns Less and Forgets Less* (2024): https://arxiv.org/abs/2405.09673

**Full fine-tuning at scale**
- Rajbhandari et al., *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models* (2020):
  https://arxiv.org/abs/1910.02054
- Zhao et al., *PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel* (2023):
  https://arxiv.org/abs/2304.11277
- Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*
  (2019): https://arxiv.org/abs/1909.08053
- PyTorch, *FSDP2: `fully_shard`*: https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html

**Parameter-efficient fine-tuning**
- Houlsby et al., *Parameter-Efficient Transfer Learning for NLP* (adapters, 2019):
  https://arxiv.org/abs/1902.00751
- Li and Liang, *Prefix-Tuning: Optimizing Continuous Prompts for Generation* (2021):
  https://arxiv.org/abs/2101.00190
- Lester et al., *The Power of Scale for Parameter-Efficient Prompt Tuning* (2021):
  https://arxiv.org/abs/2104.08691
- Liu et al., *Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning*
  (IA³, 2022): https://arxiv.org/abs/2205.05638
- Aghajanyan et al., *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning*
  (2021): https://arxiv.org/abs/2012.13255
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021): https://arxiv.org/abs/2106.09685
- Kalajdzievski, *A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA* (rsLoRA, 2023):
  https://arxiv.org/abs/2312.03732
- Liu et al., *DoRA: Weight-Decomposed Low-Rank Adaptation* (2024): https://arxiv.org/abs/2402.09353
- Meng et al., *PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models*
  (2024): https://arxiv.org/abs/2404.02948
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (2023):
  https://arxiv.org/abs/2305.14314

**Data, synthetic data and distillation**
- Wang et al., *Self-Instruct: Aligning Language Models with Self-Generated Instructions* (2023):
  https://arxiv.org/abs/2212.10560
- Hsieh et al., *Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and
  Smaller Model Sizes* (2023): https://arxiv.org/abs/2305.02301
- Bai et al., *Constitutional AI: Harmlessness from AI Feedback* (2022): https://arxiv.org/abs/2212.08073
- Shumailov et al., *AI Models Collapse When Trained on Recursively Generated Data* (Nature, 2024):
  https://www.nature.com/articles/s41586-024-07566-y

**Preference optimization and reinforcement learning**
- Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*
  (2023): https://arxiv.org/abs/2305.18290
- Ethayarajh et al., *KTO: Model Alignment as Prospect Theoretic Optimization* (2024):
  https://arxiv.org/abs/2402.01306
- Tajwar et al., *Preference Fine-Tuning of LLMs Should Leverage Suboptimal, On-Policy Data* (2024):
  https://arxiv.org/abs/2404.14367
- Park et al., *Disentangling Length from Quality in Direct Preference Optimization* (2024):
  https://arxiv.org/abs/2403.19159
- Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (GRPO,
  2024): https://arxiv.org/abs/2402.03300
- DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*
  (2025): https://arxiv.org/abs/2501.12948
- Yu et al., *DAPO: An Open-Source LLM Reinforcement Learning System at Scale* (2025):
  https://arxiv.org/abs/2503.14476

**Model merging**
- Ilharco et al., *Editing Models with Task Arithmetic* (2023): https://arxiv.org/abs/2212.04089
- Yadav et al., *TIES-Merging: Resolving Interference When Merging Models* (2023):
  https://arxiv.org/abs/2306.01708
- Yu et al., *Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch*
  (DARE, 2024): https://arxiv.org/abs/2311.03099
- Goddard et al., *Arcee's MergeKit: A Toolkit for Merging Large Language Models* (2024):
  https://arxiv.org/abs/2403.13257

**Serving fine-tuned models**
- Sheng et al., *S-LoRA: Serving Thousands of Concurrent LoRA Adapters* (2024):
  https://arxiv.org/abs/2311.03285
- vLLM, *LoRA Adapters*: https://docs.vllm.ai/en/latest/features/lora.html
- llama.cpp: https://github.com/ggml-org/llama.cpp

**Libraries used in this chapter**
- TRL documentation: https://huggingface.co/docs/trl/index
- PEFT documentation: https://huggingface.co/docs/peft/index
- PEFT, *Model merging*: https://huggingface.co/docs/peft/developer_guides/model_merging
- bitsandbytes documentation: https://huggingface.co/docs/bitsandbytes/index
- Unsloth: https://github.com/unslothai/unsloth
- Axolotl: https://github.com/axolotl-ai-cloud/axolotl
- LLaMA-Factory: https://github.com/hiyouga/LLaMA-Factory
- torchtune: https://github.com/pytorch/torchtune

**Datasets used in this chapter**
- Li and Roth, *Learning Question Classifiers* (TREC question types, 2002):
  https://aclanthology.org/C02-1150/
- Socher et al., *Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank* (SST-2,
  2013): https://aclanthology.org/D13-1170/
- Cobbe et al., *Training Verifiers to Solve Math Word Problems* (GSM8K, 2021):
  https://arxiv.org/abs/2110.14168
- Hendrycks et al., *Measuring Massive Multitask Language Understanding* (MMLU, 2021):
  https://arxiv.org/abs/2009.03300
