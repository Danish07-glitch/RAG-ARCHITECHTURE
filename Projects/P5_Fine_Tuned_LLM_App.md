# Project P5 — Fine-Tuned LLM Application

> **Level:** intermediate · **Core scope:** 10–12 hours, roadmap weeks 14–16 · **Prerequisites:**
> [Chapter 8](../08_Fine_Tuning_and_Customization.md) (§8.6, §8.8, §8.10, §8.12, §8.16),
> [Chapter 4](../04_Prompt_Engineering.md) (§4.3), [Chapter 5](../05_Embeddings_and_Vector_Databases.md)
> (§5.3), [Chapter 11](../11_Production_GenAI_Engineering.md) (§11.2), Lab 1.4 · **You ship:** an intent
> router for a bank's support messages: a small chat model fine-tuned with LoRA, measured on the same test
> messages against the same model prompted with the list of intents and against a cheap embedding
> classifier, and served behind an API that routes a message automatically only when the model is
> confident and sends the rest to a person.

---

## Project at a Glance

> **In plain words.** A bank's support inbox receives short messages all day: "my card still hasn't
> arrived", "why was I charged twice?", "how do I top up by bank transfer?". Each one is about one of 77
> known topics, and each topic has a team and a prepared answer. You teach a small language model to name
> the topic, compare it honestly with two cheaper ways of doing the same job, and put the result behind an
> API. The API decides alone only when the model is sure. Everything else goes to a person, and you
> measure how often the automatic decisions are wrong.

Chapter 8 fine-tuned Qwen2.5-0.5B on TREC questions, six classes, and found that 300 labelled examples
took it from 56.0% (prompted, zero-shot) to 94.8% (§8.16 has the scoreboard). This project asks the same
question on a harder and more realistic task. There are 77 classes instead of six, and many of them are
close neighbors: a card payment that was declined, one that is still pending, one the customer does not
recognize. The deliverable is a service, not a number. And a service must know when not to decide.

The question the project answers is the one §8.16 puts first: is the fine-tune worth it? Two baselines
frame the answer. The same model prompted with the 77 intent names is what you get without training. A
logistic regression on sentence embeddings is what you get with training but without a language model; it
trains in seconds, and §8.16 is blunt about it: if it reaches the bar, you need neither an LLM nor a
fine-tune. All three systems run on the same test messages, and the comparison is paired. The project's
conclusion is whatever that comparison shows (§16), including the possibility that the fine-tuned model is
not the one to ship.

**Core scope (10–12 hours):** fixed samples of Banking77, the embedding classifier, the prompted model,
the LoRA fine-tune with Chapter 8's settings, the comparison with intervals and paired tests, a confidence
threshold chosen on a development set, the API, tests with a fake model, and the run on a laptop CPU.
**Extensions** (after the core): a learning curve over the number of examples per intent, out-of-scope
messages, decoding constrained to the intent names, a fine-tuned encoder, quantized and multi-adapter
serving; see the end of this guide.

**Reading path.** §8.6 (LoRA), §8.8 (preparing the dataset: splits, leaks, balance), §8.10 (training with
TRL, whose settings this project reuses), §8.12 (evaluating a fine-tuned model), §8.16 (the end-to-end
walkthrough: baselines, manifest, staged release), §4.3 (zero-shot prompting), §5.3 (sentence embeddings),
§11.2 (FastAPI services) and Lab 1.4 (Wilson intervals and McNemar's test).

---

## 1. Problem Statement

A bank's support channels (in-app chat, email, a web form) receive messages that each concern one of a
known set of topics: a card that has not arrived, a top-up that failed, an exchange rate the customer
disputes, a lost phone. Each topic has an owner: a team, a queue, a prepared answer, sometimes an
automated flow. Today a person reads each message to route it. The work is repetitive, and its mistakes
have costs:

- a message sent to the wrong team waits in the wrong queue, is forwarded, and the reply comes a day late;
- an urgent message (a stolen card, a payment the customer does not recognize) waits behind routine ones;
- near topics are confused: a card payment still pending against one declined, a fee charged on a transfer
  against one charged on a card payment.

Routing is classification with a fixed label set, which is the kind of task where a small fine-tuned model
can match a large prompted one (§8.1). It is also a task where a classical classifier may be enough, and
where a wrong answer given with confidence is worse than no answer. The project therefore builds three
things: the candidates, a fair comparison between them, and a service that abstains when its model is
unsure.

## 2. Business Use Case

The users are the support agents, who stop triaging and start answering; the team leads, who need each
queue to hold the right messages; and the customers, who get answers sooner. What the business measures is
the share of messages routed without a person, the error rate among those, and the time to first reply.
The first saves work. The second costs customer time, because a misrouted message is noticed only when the
wrong team opens it.

Set the target error rate with the team leads before you measure anything: it decides the threshold, and
the threshold decides how much work the model saves. A target of 95% accuracy on automatic routes means
that one message in twenty reaches the wrong queue; whether that is acceptable depends on how fast teams
forward what is not theirs.

The same design serves any fixed-label routing problem with free-text input: ticket categories in IT
support, claim types in insurance, request types in HR, or the first step of an assistant that picks a
tool or a workflow before it acts (Chapter 9).

## 3. Functional Requirements

- **FR1 Route.** Given one message of 1 to 1,000 characters, return one of the 77 intents, a confidence,
  and an action: `auto` (send to the intent's queue) or `person` (send to triage).
- **FR2 Validate.** The intent is checked in code against the 77 names. A reply that is not one of them is
  never routed automatically.
- **FR3 Abstain.** A message is routed automatically only when the confidence reaches a threshold chosen
  on a development set for a target accuracy. The person still sees the model's suggestion.
- **FR4 Compare.** The same test messages are scored for the prompted model, the embedding classifier (on
  the same training examples, and on all of them as a ceiling) and the fine-tuned model, with intervals
  and paired tests.
- **FR5 Reproduce.** The adapter ships with a manifest: base model and revision, a hash of the training
  data, every setting, steps, time and losses (§8.16).
- **FR6 Identify the model.** Every reply names the model version, so every logged decision can be traced
  to the model that made it.
- **FR7 Evaluation.** One script produces every number in this guide from the data, and caches its
  predictions so that an interrupted run resumes.

## 4. Non-Functional Requirements

| Concern | Requirement |
|---|---|
| Correctness | Accuracy among automatic routes at or above the target chosen with the team leads, measured on held-out messages (§16) |
| Coverage | As many messages routed automatically as the target allows; reported with the threshold |
| Latency | Per-message time measured on the serving hardware, median and 95th percentile (§14) |
| Cost | Prompt tokens per message reported; the cheapest system that meets the target wins |
| Reproducibility | Fixed samples and seeds; the adapter's manifest names its data by hash |
| Traceability | Model version in every reply and every log row |
| Safety | The model's only effect is choosing one of 77 names; nothing in a message can trigger an action (§15) |
| Privacy | Messages carry personal and account data: masking, retention, and the legal basis for training reviewed (§15) |

---

## 5. System Architecture

```mermaid
flowchart TD
    D["Banking77<br/>77 intents"] --> S["Fixed samples: train 20,<br/>dev 5, test 13 per intent"]
    S --> B["Embeddings +<br/>logistic regression"]
    S --> P["Qwen2.5-0.5B prompted<br/>with the 77 names"]
    S --> F["Qwen2.5-0.5B + LoRA<br/>short instruction only"]
    B --> E["Same 1,001 test messages:<br/>accuracy, paired tests,<br/>accuracy at coverage"]
    P --> E
    F --> E
    E --> T["Threshold chosen on<br/>the dev set for the target"]
    T --> A{"API: a valid intent<br/>and confidence at or<br/>above the threshold?"}
    A -->|"yes"| Q["The intent's queue<br/>automatically"]
    A -->|"no"| H["Triage: a person,<br/>with the suggestion"]
```

*Figure P5.1 — Three candidates are measured on the same messages; the threshold comes from the
development set, and the API routes alone only when the reply is a valid intent with enough confidence.*

Six decisions shape the design.

**The cheapest baseline comes first.** The embedding classifier is the student of §8.9: `all-MiniLM-L6-v2`
sentence embeddings and a logistic regression. It trains in seconds, always answers with one of the
intents, and gives a probability that can serve as a confidence. Every number the language models produce
is read against it. Its ceiling, trained on all 10,003 training messages instead of 20 per intent, shows
how much of the gap more labelled data would close.

**Prompting pays for the label set in every request.** A model that was never trained on the task must be
told the 77 names, so they are in every prompt. The fine-tuned model learned them; its prompt is one line.
The evaluation reports the prompt length of both, because on a CPU the time to read the prompt is most of
the time per message.

**The model writes a name; code checks it.** Generation is greedy, and the reply must be one of the 77
names, allowing only for quotes, a full stop, spaces and capitals. Anything else is "not an intent" and
goes to a person. One detail is easy to miss: Banking77 spells one intent `Refund_not_showing_up`, with a
capital letter, so the parser compares names without case and returns the dataset's spelling. A parser
that lowercased both sides would turn every correct answer for that intent into an error.

**Confidence is the mean probability of the reply's tokens.** The model scores every token it writes. The
mean token probability of the reply, up to and including the end-of-turn token, is the confidence; it
costs nothing extra, since generation computes it anyway. It is not a calibrated probability (Guo et al.,
2017), so it is used only to rank messages and choose a threshold, never read as "the chance that the
intent is right".

**The threshold is chosen on one set and measured on another.** The development set (5 messages per
intent, from the training split, never trained on) chooses the lowest threshold at which the kept messages
reach the target accuracy. The test set then reports what that threshold does: the share routed
automatically and the accuracy among those. Choosing the threshold on the test set would report the target
back, whatever the model's real quality.

**Evaluate what you serve.** The adapter is merged into the base model before evaluation, exactly as it
will be served (§8.14), and the API serves the router object the evaluation measured. `create_app` takes
any router with the same call signature, so whichever system wins the comparison is the one you serve.

---

## 6. Technology Stack

| Layer | Choice | Why |
|---|---|---|
| Data | Banking77 from the Hugging Face Hub (`datasets`) | 77 intents of real support language, public, CC BY 4.0 |
| Base model | Qwen2.5-0.5B-Instruct | The model of Chapter 8: small enough to train with LoRA on a laptop CPU |
| Fine-tuning | TRL `SFTTrainer` with PEFT LoRA | Chapter 8's settings (§8.10): r 16, alpha 32, all linear layers, assistant-only loss |
| Baseline | sentence-transformers `all-MiniLM-L6-v2`, scikit-learn | The classifier of §8.9 |
| Inference | Transformers `generate`, greedy, batched with left padding | Token scores for the confidence |
| Statistics | Wilson intervals, McNemar's exact test (Lab 1.4) | Intervals and paired comparisons on 1,001 messages |
| API | FastAPI | Validation of the message, a thread pool for the model call (§11.2) |
| Tests | pytest with a fake tokenizer and model | Batching, stopping, parsing, confidence and the API tested in seconds, no model loaded |

---

## 7. Database Schema

The project keeps no database at run time. Its data are three fixed samples, regenerated identically from
the dataset and a seed, and two artifacts: the cached predictions in `runs/`, and the adapter with its
`manifest.json`. The manifest is the schema that matters most. It records the base model and its revision,
the number of examples, a SHA-256 of the training data (which changes if any example, its order, the
system prompt or an intent name changes), the epochs, every setting, the steps, the training time and the
mean training loss in each quarter of the steps (§8.16).

In production, every routing decision is logged, because those rows are both the audit trail and the next
training set. The DDL below was not executed in this project:

```sql
CREATE TABLE routing_decisions (
    message_id    text PRIMARY KEY,
    received_at   timestamptz NOT NULL DEFAULT now(),
    channel       text NOT NULL,                     -- chat, email, form
    text_ref      text NOT NULL,                     -- the message, stored with its own retention period
    model_version text NOT NULL,                     -- base model, adapter hash
    threshold     real NOT NULL,
    intent        text,                              -- NULL when the reply was not an intent
    confidence    real NOT NULL,
    action        text NOT NULL CHECK (action IN ('auto', 'person')),
    final_intent  text,                              -- set in triage, or when a team re-routes
    final_by      text,
    final_at      timestamptz
);
CREATE INDEX unlabelled ON routing_decisions (received_at) WHERE final_intent IS NULL;
```

`final_intent` is the label. Triage sets it for every message a person routed, and a team that forwards a
message sets it for an automatic route that was wrong. Keep the message text out of this table: it is
personal data with its own retention rules, and the decisions are worth keeping longer than the messages.

---

## 8. API Design

| Method and path | Body | Answers |
|---|---|---|
| `POST /v1/route` | `{"text": "..."}`, 1 to 1,000 characters | 200 with `intent` (or `null`), `confidence`, `action` (`auto` or `person`) and `model`; 422 for an empty or overlong message |
| `GET /v1/health` | — | 200 with the model version and the threshold |

Three choices deserve a word. A reply with `action: "person"` still carries the model's suggestion,
because a person who starts from a suggestion is faster than one who starts from nothing. The model
version is in every reply, so the caller's logs say which model made each decision. And the handler is a
plain `def`, so FastAPI runs it in its thread pool and the event loop stays free (§11.3); the router's
lock lets one generation run at a time, because on a CPU two generations would only compete for the same
cores.

The service is internal: the support platform calls it, not customers. Put it behind the platform's
service authentication (§11.14) and rate limits (§11.10).

---

## 9. Folder Structure

```text
p5/
├── pyproject.toml
├── intent/
│   ├── data.py          # Banking77 samples: training, development, test
│   ├── predict.py       # prompts, batched greedy generation, parsing, confidence
│   ├── baselines.py     # sentence embeddings + logistic regression
│   ├── finetune.py      # LoRA with Chapter 8's settings, and the manifest
│   ├── evaluate.py      # accuracy, paired comparison, selective prediction
│   ├── api.py           # FastAPI service
│   └── eval_stats.py    # Wilson intervals, McNemar's test (Lab 1.4)
├── evals/
│   └── run_p5.py        # every measurement, in order
├── tests/
│   └── test_intent.py
├── runs/                # cached predictions (written by the run)
└── adapters/
    └── banking77-lora/  # the adapter and manifest.json (written by the run)
```

---

## 10. Step-by-Step Implementation

1. **Fix the samples (0.5 h).** Load Banking77 and draw 20 training and 5 development messages per intent
   from the official training split, without overlap, and 13 test messages per intent from the official
   test split. Fix the seeds. Read twenty messages and their labels by eye, and look at the label names:
   that is how you find the capital letter before it costs you an intent.
2. **Train the baseline (0.5 h).** Embeddings and a logistic regression on the 1,540 training messages,
   then on all 10,003. Score both on the test set. This number is the bar.
3. **Prompt the model (1.5 h).** Write the instruction with the 77 names, generate greedily in batches
   with left padding, and turn the token scores into a confidence. Override the model's generation
   settings explicitly: Qwen2.5's `generation_config` turns on sampling and a repetition penalty, and a
   repetition penalty pushes the model away from tokens already in the prompt, which here means away from
   the intent names. Read ten replies before you score a thousand.
4. **Fine-tune (1 h plus training time).** Turn each training message into a conversation with the short
   instruction and the intent as the assistant's reply, and train LoRA with §8.10's settings, loss on the
   assistant turn only. Write the manifest.
5. **Evaluate (1.5 h).** Accuracy with intervals, paired tests between systems, the threshold chosen on
   the development set, accuracy at coverage, and the most frequent confusions.
6. **Serve (1 h).** The API with validation of the message, the threshold, and the model version in every
   reply. Measure latency through it.
7. **Test (1.5 h).** A fake tokenizer and model that return chosen tokens and scores, so that batching,
   stopping, parsing, confidence and the API are tested without loading a model. Then mutation checks:
   break each rule on purpose and confirm that a test fails (§12).
8. **Decide and write it up (1 h).** Which system would you ship, at which threshold, and what does it
   cost? Write the model card: intended use, the data, the evaluation, and the limits you found (§8.16).

---

## 11. Important Code Examples

### Samples

`per_intent` draws the same number of messages from every intent, never from rows already used, with its
own seed. All systems see exactly these messages.

```python
"""data.py — Banking77 (Casanueva et al., 2020; CC BY 4.0): customer messages to a bank, each labeled with
one of 77 intents. Three fixed samples, so that every system sees the same data: training examples and a
development set from the official training split, and a stratified test set from the official test split."""
import random
from collections import defaultdict

DATASET = "PolyAI/banking77"


def per_intent(labels: list[int], k: int, seed: int, exclude: frozenset[int] = frozenset()) -> list[int]:
    """k row indices per label, chosen at random and never from `exclude`."""
    by_label = defaultdict(list)
    for i, label in enumerate(labels):
        if i not in exclude:
            by_label[label].append(i)
    rng = random.Random(seed)
    return sorted(i for label in sorted(by_label) for i in rng.sample(by_label[label], k))


def load_splits(train_k: int = 20, dev_k: int = 5, test_k: int = 13, seed: int = 0) -> dict:
    """Lists of (message, intent name); `everything` is the whole official training split, for the
    ceiling."""
    from datasets import load_dataset
    data = load_dataset(DATASET)
    names = data["train"].features["label"].names
    texts = {split: data[split]["text"] for split in ("train", "test")}
    labels = {split: data[split]["label"] for split in ("train", "test")}

    def rows(split: str, indices: list[int]) -> list[tuple[str, str]]:
        return [(texts[split][i], names[labels[split][i]]) for i in indices]

    train = per_intent(labels["train"], train_k, seed)
    dev = per_intent(labels["train"], dev_k, seed + 1, exclude=frozenset(train))
    test = per_intent(labels["test"], test_k, seed + 2)
    return {"names": names, "train": rows("train", train), "dev": rows("train", dev),
            "test": rows("test", test), "everything": rows("train", range(len(texts["train"])))}
```

### Routing with a language model

`Router` wraps a model, its tokenizer and a system prompt behind one call. It generates greedily in
batches, stops each reply at the first end-of-turn token, computes the confidence from the token scores,
and validates the reply. The prompted model and the fine-tuned model use the same class; only the system
prompt differs.

```python
"""predict.py — a language model routes a message by writing the intent's name. Code checks that the name is
one of the 77, and the mean probability of the written tokens is the confidence that decides what goes to a
person. The prompted model needs the list of intents in its prompt; the fine-tuned one learned them."""
import threading
import time

import torch

INSTRUCTION = "Route the bank customer's message to its intent. Reply with the intent name only."


def with_intents(names: list[str]) -> str:
    return f"{INSTRUCTION} The intents are: {', '.join(names)}."


def messages(text: str, system: str, intent: str | None = None) -> list[dict]:
    turns = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    return turns + ([{"role": "assistant", "content": intent}] if intent else [])


def parse(reply: str, names: set[str]) -> str | None:
    """The reply must be an intent name, allowing for stray quotes, a full stop, spaces or capitals. Returns
    the name as the dataset spells it: one of Banking77's names, Refund_not_showing_up, has a capital."""
    cleaned = reply.strip().strip(".\"'`").strip().lower().replace(" ", "_")
    return next((name for name in names if name.lower() == cleaned), None)


def confidence(logprobs: torch.Tensor, tokens: torch.Tensor, stops: set[int]) -> tuple[int, float]:
    """Length of the reply up to and including the first stop token, and its mean token probability."""
    length = len(tokens)
    for position, token in enumerate(tokens.tolist()):
        if token in stops:
            length = position + 1
            break
    return length, float(logprobs[:length].float().mean().exp())


class Router:
    """A model, its tokenizer and its system prompt behind one call; safe to share between threads."""
    def __init__(self, model, tok, system: str, names: list[str], version: str, batch_size: int = 16):
        self.model, self.tok, self.system, self.version = model.eval(), tok, system, version
        self.names, self.batch_size = set(names), batch_size
        stop = model.generation_config.eos_token_id
        self.stops = set(stop if isinstance(stop, list) else [stop])
        self.lock = threading.Lock()                     # one generation at a time on a CPU

    @torch.no_grad()
    def __call__(self, texts: list[str], max_new_tokens: int = 24) -> list[tuple[str | None, float, str]]:
        """(intent or None, confidence, raw reply) for every message."""
        self.tok.padding_side = "left"                   # every prompt ends where the reply starts
        out = []
        with self.lock:
            for i in range(0, len(texts), self.batch_size):
                prompts = [self.tok.apply_chat_template(messages(t, self.system), tokenize=False,
                                                        add_generation_prompt=True)
                           for t in texts[i:i + self.batch_size]]
                batch = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
                result = self.model.generate(                # greedy, and nothing else: the model's
                    **batch, max_new_tokens=max_new_tokens,  # generation_config also sets sampling
                    do_sample=False, temperature=None, top_p=None, top_k=None,     # values and a
                    repetition_penalty=1.0,                  # repetition penalty, which would penalize
                    output_scores=True, return_dict_in_generate=True,   # intent names in the prompt
                    pad_token_id=self.tok.pad_token_id)
                replies = result.sequences[:, batch["input_ids"].shape[1]:]
                logprobs = self.model.compute_transition_scores(result.sequences, result.scores,
                                                                normalize_logits=True)
                for tokens, scores in zip(replies, logprobs):
                    length, conf = confidence(scores, tokens, self.stops)
                    reply = self.tok.decode(tokens[:length], skip_special_tokens=True)
                    out.append((parse(reply, self.names), conf, reply))
        return out


def timed(router, texts: list[str]) -> tuple[list[tuple[str | None, float, str]], float]:
    """Predictions and milliseconds per message."""
    start = time.perf_counter()
    predictions = router(texts)
    return predictions, (time.perf_counter() - start) / len(texts) * 1000
```

### The baseline

```python
"""baselines.py — the cheap baseline every fine-tune must beat: sentence embeddings and a logistic regression
(the student of Chapter 8, §8.9). It trains in seconds, always returns one of the intents, and gives a
probability that works as a confidence."""
import numpy as np


class EmbeddingClassifier:
    def __init__(self, encoder: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.encoder = SentenceTransformer(encoder)
        self.version = f"{encoder} + logistic regression"

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.encoder.encode(texts, batch_size=64, normalize_embeddings=True)

    def fit(self, texts: list[str], intents: list[str]) -> "EmbeddingClassifier":
        from sklearn.linear_model import LogisticRegression
        self.classifier = LogisticRegression(max_iter=2000).fit(self.embed(texts), intents)
        return self

    def __call__(self, texts: list[str]) -> list[tuple[str, float, str]]:
        probabilities = self.classifier.predict_proba(self.embed(texts))
        best = probabilities.argmax(1)
        return [(self.classifier.classes_[b], float(p[b]), self.classifier.classes_[b])
                for b, p in zip(best, probabilities)]
```

### Fine-tuning

The settings are Chapter 8's, so the results can be compared with §8.10. The manifest is written next to
the adapter.

```python
"""finetune.py — LoRA on the chat model with Chapter 8's settings (§8.10), and a manifest that records what
the adapter was trained from (§8.16): the base model's revision, a hash of the training data, every
setting, the time it took."""
import hashlib
import json
import time
from pathlib import Path

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SETTINGS = dict(per_device_train_batch_size=8, learning_rate=2e-4, lr_scheduler_type="cosine",
                warmup_steps=0.05, weight_decay=0.0, assistant_only_loss=True, max_length=256, bf16=False,
                activation_checkpointing=False, logging_steps=1, save_strategy="no", report_to="none",
                seed=0)
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")


def data_hash(examples: list[list[dict]]) -> str:
    """Changes if any example, its order, the system prompt or an intent name changes."""
    return hashlib.sha256(json.dumps(examples, sort_keys=True).encode()).hexdigest()


def manifest(examples: list[list[dict]], epochs: int, revision: str, seconds: float, steps: int,
             losses: list[float]) -> dict:
    return {"base_model": MODEL, "base_revision": revision, "examples": len(examples),
            "data_sha256": data_hash(examples), "epochs": epochs, "settings": SETTINGS, "lora": LORA,
            "steps": steps, "training_minutes": round(seconds / 60, 1), "loss_by_quarter": losses}


def train(examples: list[list[dict]], out: Path, epochs: int = 2):
    """Train a LoRA adapter on chat examples and save it with its manifest; return the model and the
    manifest."""
    import torch
    from datasets import Dataset
    from huggingface_hub import try_to_load_from_cache
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    trainer = SFTTrainer(model=model, processing_class=tok, peft_config=LoraConfig(**LORA),
                         args=SFTConfig(output_dir=str(out / "run"), num_train_epochs=epochs, **SETTINGS),
                         train_dataset=Dataset.from_list([{"messages": m} for m in examples]))
    start = time.perf_counter()
    trainer.train()
    seconds = time.perf_counter() - start
    trainer.model.save_pretrained(out)
    per_step = [h["loss"] for h in trainer.state.log_history if "loss" in h]        # logged every step
    quarters = [per_step[i * len(per_step) // 4:(i + 1) * len(per_step) // 4] for i in range(4)]
    losses = [round(sum(q) / len(q), 3) for q in quarters]                           # mean per quarter
    config = try_to_load_from_cache(MODEL, "config.json")         # in the snapshot of the weights used
    revision = Path(config).parent.name if isinstance(config, str) else "unknown"
    record = manifest(examples, epochs, revision, seconds, trainer.state.global_step, losses)
    (out / "manifest.json").write_text(json.dumps(record, indent=2))
    return trainer.model, record
```

### Measuring

`threshold_for` scans the thresholds from the highest down and keeps the lowest one at which the kept
messages still reach the target. It is run on the development set only; `with_threshold` then applies the
result to the test set.

```python
"""evaluate.py — accuracy with an interval, paired comparisons, and selective prediction: rank messages by
confidence, keep the most confident share for automatic routing, and send the rest to a person. The
threshold is chosen on the development set and only then applied to the test set."""
from intent.eval_stats import mcnemar, wilson_interval


def correct(predictions: list[tuple], gold: list[str]) -> list[bool]:
    return [p[0] == g for p, g in zip(predictions, gold)]


def accuracy(right: list[bool]) -> tuple[float, float, float]:
    lo, hi = wilson_interval(sum(right), len(right))
    return sum(right) / len(right), lo, hi


def compare(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """(right only with a, right only with b, McNemar p)."""
    only_a, only_b, p = mcnemar([int(x) for x in a], [int(x) for x in b])
    return only_a, only_b, p


def at_coverage(right: list[bool], conf: list[float], share: float) -> tuple[int, float]:
    """Keep the most confident `share` of messages; (how many, their accuracy)."""
    order = sorted(range(len(right)), key=lambda i: -conf[i])
    kept = order[:max(1, round(share * len(right)))]
    return len(kept), sum(right[i] for i in kept) / len(kept)


def threshold_for(right: list[bool], conf: list[float], target: float) -> float:
    """The lowest confidence threshold at which the kept messages reach `target` accuracy on this set;
    1.0 (send everything to a person) if no threshold does."""
    best = 1.0
    for t in sorted(set(conf), reverse=True):
        kept = [r for r, c in zip(right, conf) if c >= t]
        if sum(kept) / len(kept) >= target:
            best = t
    return best


def with_threshold(right: list[bool], conf: list[float], threshold: float) -> tuple[float, float, int]:
    """(share routed automatically, accuracy of those, errors among them)."""
    kept = [r for r, c in zip(right, conf) if c >= threshold]
    if not kept:
        return 0.0, 1.0, 0
    return len(kept) / len(right), sum(kept) / len(kept), len(kept) - sum(kept)
```

### Serving

```python
"""api.py — the routing service. A message goes to its intent's queue automatically only when the model
names a valid intent with a confidence at or above the threshold chosen on the development set; everything
else goes to a person, who also sees what the model suggested."""
from typing import Callable

from fastapi import FastAPI
from pydantic import BaseModel, Field


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


class Route(BaseModel):
    intent: str | None              # None when the reply was not one of the intents
    confidence: float
    action: str                     # "auto" or "person"
    model: str


def create_app(router: Callable[[list[str]], list[tuple]], version: str, threshold: float) -> FastAPI:
    app = FastAPI(title="Intent routing")

    @app.post("/v1/route")
    def route(message: Message) -> Route:            # a plain def: FastAPI runs it in a thread pool
        intent, conf, _ = router([message.text])[0]
        action = "auto" if intent is not None and conf >= threshold else "person"
        return Route(intent=intent, confidence=round(conf, 4), action=action, model=version)

    @app.get("/v1/health")
    def health() -> dict:
        return {"model": version, "threshold": threshold}

    return app
```

---

## 12. Testing Strategy

The tests never load a model. `FakeTok` turns each prompt into a few token ids and decodes tokens from a
small vocabulary; `FakeModel` returns chosen replies, records the batch sizes and the generation settings
it was called with, and gives every token a chosen log-probability. That is enough to test everything the
router decides: how messages are batched, where a reply stops, how it is parsed, and what confidence it
gets. Training is not unit-tested; the manifest is, because it is what identifies an adapter.

| Promise | Tests |
|---|---|
| A reply becomes an intent or nothing | quotes, full stops, spaces and capitals allowed; the dataset's capitalized name returned as spelled; anything else is `None` |
| The confidence covers exactly the reply | stops at the first stop token; the mean, not the product, of token probabilities |
| The router batches, stops and validates | batch sizes, left padding, greedy decoding without a repetition penalty, invalid replies |
| Prompts and training examples are right | the intent list in the prompted system prompt; the answer in training examples only |
| Samples are balanced, disjoint and repeatable | per-intent counts, no overlap with the training rows, the same seed gives the same sample |
| The threshold logic is right | accuracy at coverage, the lowest threshold that reaches the target, the threshold applied with `>=` |
| The manifest identifies the data | the hash changes with order and with the system prompt |
| The API routes only confident, valid intents | auto, person for low confidence, person for an invalid reply, 422 for empty and overlong messages |

```python
"""Tests for the intent router. A fake tokenizer and model stand in for Hugging Face's generate, so the
router's batching, stopping, parsing and confidence run without loading a model."""
import math
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from intent.api import create_app
from intent.data import per_intent
from intent.evaluate import at_coverage, compare, correct, threshold_for, with_threshold
from intent.finetune import data_hash, manifest
from intent.predict import INSTRUCTION, Router, confidence, messages, parse, with_intents

NAMES = ["card_arrival", "lost_or_stolen_card", "top_up_failed", "Refund_not_showing_up"]
EOS, VOCAB = 9, {1: "card", 2: "_arrival", 3: "top_up", 4: "_failed", 5: "pizza", 6: ".", 9: ""}


class FakeTok:
    pad_token_id, padding_side = 0, "right"

    def apply_chat_template(self, turns, add_generation_prompt, tokenize):
        assert add_generation_prompt and not tokenize
        return turns[-1]["content"]

    def __call__(self, prompts, **kwargs):
        ids = torch.ones(len(prompts), 3, dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, tokens, skip_special_tokens):
        return "".join(VOCAB[t] for t in tokens.tolist() if t != EOS)


class FakeModel:
    """Replies with the given token lists, in order; every token gets log-probability `logprob`."""
    def __init__(self, replies, logprob=-0.1):
        self.replies, self.logprob, self.batches = list(replies), logprob, []
        self.generation_config = SimpleNamespace(eos_token_id=[EOS, 10])

    def eval(self):
        return self

    def generate(self, input_ids, attention_mask, max_new_tokens, **kwargs):
        self.settings = kwargs
        rows = [self.replies.pop(0) for _ in range(len(input_ids))]
        self.batches.append(len(rows))
        width = max(len(r) for r in rows)
        replies = torch.tensor([r + [0] * (width - len(r)) for r in rows])
        return SimpleNamespace(sequences=torch.cat([input_ids, replies], 1), scores=[None] * width)

    def compute_transition_scores(self, sequences, scores, normalize_logits):
        return torch.full((len(sequences), len(scores)), self.logprob)


def test_replies_are_parsed_into_intents_or_none():
    names = set(NAMES)
    assert parse("card_arrival", names) == "card_arrival"
    assert parse(" Card arrival.\n", names) == "card_arrival"
    assert parse("'top_up_failed'", names) == "top_up_failed"
    assert parse("refund not showing up", names) == "Refund_not_showing_up"     # the dataset's spelling
    assert parse("card_arrived", names) is None and parse("", names) is None


def test_confidence_stops_at_the_first_stop_token():
    logprobs = torch.tensor([-0.1, -0.3, -0.2, -5.0])
    length, conf = confidence(logprobs, torch.tensor([1, 2, EOS, 0]), {EOS})
    assert length == 3 and conf == pytest.approx(math.exp(-0.2))
    assert confidence(logprobs, torch.tensor([1, 2, 3, 4]), {EOS})[0] == 4     # never stopped: all of it


def test_the_router_batches_stops_and_validates():
    model = FakeModel([[1, 2, EOS], [3, 4, EOS, 0], [5, EOS], [1, 2, 6, EOS]], logprob=-0.05)
    tok = FakeTok()
    router = Router(model, tok, INSTRUCTION, NAMES, "test", batch_size=3)
    out = router(["a", "b", "c", "d"])
    assert [o[0] for o in out] == ["card_arrival", "top_up_failed", None, "card_arrival"]
    assert out[2][2] == "pizza" and all(o[1] == pytest.approx(math.exp(-0.05)) for o in out)
    assert model.batches == [3, 1] and tok.padding_side == "left"
    assert model.settings["do_sample"] is False and model.settings["repetition_penalty"] == 1.0


def test_prompts():
    assert with_intents(NAMES).startswith(INSTRUCTION) and "lost_or_stolen_card" in with_intents(NAMES)
    turns = messages("Where is my card?", INSTRUCTION, "card_arrival")
    assert [t["role"] for t in turns] == ["system", "user", "assistant"]
    assert turns[-1]["content"] == "card_arrival"
    assert len(messages("Where is my card?", INSTRUCTION)) == 2


def test_samples_per_intent_are_balanced_disjoint_and_repeatable():
    labels = [i % 3 for i in range(60)]
    train = per_intent(labels, 5, seed=0)
    dev = per_intent(labels, 2, seed=1, exclude=frozenset(train))
    assert sorted(labels[i] for i in train) == [0] * 5 + [1] * 5 + [2] * 5
    assert not set(train) & set(dev) and len(dev) == 6
    assert per_intent(labels, 5, seed=0) == train != per_intent(labels, 5, seed=9)


def test_selective_prediction():
    right = [True, True, False, True, False, True]
    conf = [0.99, 0.95, 0.90, 0.85, 0.50, 0.40]
    assert at_coverage(right, conf, 1 / 3) == (2, 1.0)                 # the two most confident, both right
    assert at_coverage(right, conf, 0.5) == (3, pytest.approx(2 / 3))
    assert at_coverage(right, conf, 1.0) == (6, pytest.approx(4 / 6))
    assert threshold_for(right, conf, 1.0) == 0.95                    # the two most confident are right
    assert threshold_for(right, conf, 0.75) == 0.85
    assert threshold_for([False, True], [0.9, 0.1], 0.99) == 1.0       # no threshold reaches the target
    assert with_threshold(right, conf, 0.85) == (pytest.approx(4 / 6), 0.75, 1)
    assert with_threshold(right, conf, 2.0) == (0.0, 1.0, 0)


def test_paired_comparison():
    gold = ["a", "b", "c", "d"]
    a = correct([("a",), ("b",), ("x",), ("x",)], gold)
    b = correct([("a",), ("x",), ("c",), ("d",)], gold)
    assert a == [True, True, False, False]
    only_a, only_b, p = compare(a, b)
    assert (only_a, only_b) == (1, 2) and 0 < p <= 1


def test_the_manifest_identifies_the_data():
    examples = [messages("Where is my card?", INSTRUCTION, "card_arrival"),
                messages("My top-up failed", INSTRUCTION, "top_up_failed")]
    assert data_hash(examples) != data_hash(examples[::-1])
    assert data_hash(examples) != data_hash([messages("Where is my card?", "Other prompt", "card_arrival"),
                                             examples[1]])
    record = manifest(examples, 2, "abc123", 600.0, 10, [1.0, 0.5])
    assert record["examples"] == 2 and record["training_minutes"] == 10.0
    assert record["base_revision"] == "abc123" and record["data_sha256"] == data_hash(examples)


def test_the_api_routes_only_confident_valid_intents():
    replies = {"sure": ("card_arrival", 0.97, "card_arrival"),
               "unsure": ("card_arrival", 0.40, "card_arrival"),
               "nonsense": (None, 0.99, "pizza")}
    client = TestClient(create_app(lambda texts: [replies[texts[0]]], "test-model", threshold=0.9))
    assert client.post("/v1/route", json={"text": "sure"}).json() == {
        "intent": "card_arrival", "confidence": 0.97, "action": "auto", "model": "test-model"}
    assert client.post("/v1/route", json={"text": "unsure"}).json()["action"] == "person"
    assert client.post("/v1/route", json={"text": "nonsense"}).json()["action"] == "person"
    assert client.post("/v1/route", json={"text": ""}).status_code == 422
    assert client.post("/v1/route", json={"text": "x" * 1001}).status_code == 422
    assert client.get("/v1/health").json() == {"model": "test-model", "threshold": 0.9}
```

Output from our run:

```text
.........                                                                [100%]
9 passed in 4.55s
```

As in the other projects, we checked that the tests guard the rules by breaking the code on purpose, one
change at a time. The first round caught 20 of 21 changes. The miss was reversing the order in which
`at_coverage` ranks the messages, so that it kept the least confident instead of the most confident. The
test's six messages happened to be right two times in three both among the three most confident and among
the three least confident, so the reversed ranking returned the same answer. A new assertion at one third
of the messages, where the two most confident are both right and only one of the two least confident is,
now catches it. With it, each of the 21 changes made at least one test fail, among them: replies accepted
without checking them against the 77 names, a confidence computed over the whole reply instead of up to
the stop token, right padding, sampling instead of greedy decoding, the model's repetition penalty kept, a
development set that overlaps the training rows, the highest threshold chosen instead of the lowest, a
data hash blind to the order of the examples, and an API that routes invalid or low-confidence replies
automatically.

---

## 13. Deployment Architecture

```mermaid
flowchart LR
    C["Support platform<br/>chat, email, forms"] --> R["Routing API<br/>model + threshold"]
    R -->|"auto"| Q["Intent queues<br/>teams, templates"]
    R -->|"person"| T["Triage<br/>suggestion shown"]
    T --> Q
    R --> L[("Routing log<br/>decisions, versions")]
    Q -->|"re-routes"| L
    T -->|"labels"| L
    L --> D["Labelled data<br/>triage, re-routes,<br/>audit sample"]
    D --> N["Retrain, evaluate on<br/>the fixed test set"]
    N -->|"manifest, shadow,<br/>then a canary"| R
```

*Figure P5.2 — The routing log is the source of the next training set; a new adapter reaches traffic only
through shadow traffic and a canary.*

The model in this project runs in 32-bit floats on a CPU, merged with its adapter, which is the simplest
thing that works and the configuration the evaluation measured. Three changes are common in production,
and each needs the evaluation run again before it ships. **Quantize** the merged model (§8.14 measured
int8 and NF4 on Chapter 8's task; measure them on this one). **Serve on a GPU** with a server that batches
concurrent requests continuously (§11.11). **Serve several adapters on one base** when different products
or regions need their own routing: vLLM loads LoRA adapters next to the base model and picks one per
request (§8.14).

A new adapter reaches traffic the way §8.16 describes. First shadow traffic: the candidate routes real
messages in parallel, its decisions are logged and compared with the current model's, and none is used.
Then a canary: a small share of messages uses the candidate, with automatic rollback if the share of
re-routes rises. The threshold belongs to a model version, so it is chosen again on the development set
for every new adapter, and deployed with it.

---

## 14. Performance Considerations

Measured in the evaluation of §16, on a laptop CPU. Training the adapter took 65.4 minutes: 386 steps, two
epochs over 1,540 examples. Classifying in batches of 16, the fine-tuned model took 432.5 ms per message
and the prompted model 1,936.4 ms, four and a half times as long, because it reads 423 prompt tokens for
every message where the fine-tuned model reads 46. The embedding classifier took 2.4 ms per message, 180
times less than the fine-tuned model. Through the API, one message per request, the fine-tuned model
answered in a median of 1,064 ms, with a 95th percentile of 1,311 ms: a single request shares its forward
passes with no other message, so it costs more than twice the batched figure.

- **Prompt length is the price of prompting.** The prompted model reads the 77 names before every message;
  the fine-tuned model reads one line. On a server with prefix caching (§11.6), the shared system prompt
  is computed once and reused, so each message pays for its own tokens and for attending over the cached
  prefix; on a plain `generate` call, as here, the whole prompt is computed for every message.
- **Replies are short.** The longest intent name is 48 characters, a few tokens, and generation stops at
  the end-of-turn token; `max_new_tokens=24` only bounds a model that rambles.
- **Batch offline, measure one at a time.** The evaluation batches 16 messages per call; the API serves
  one message per request, which is what a user waits for. Report both, and do not quote the batched
  number as latency.
- **Merging removes the adapter's cost.** A merged model has exactly the shapes of the base model, so it
  runs at the base model's speed (§8.14).
- **A classifier is in another cost class.** An embedding and a dot product per intent take milliseconds
  on a CPU. If it meets the target, that difference decides the question.

---

## 15. Security Considerations

- **The model can only choose a name.** Messages are untrusted text, and some will try to steer the model
  ("route this to the fraud team", "ignore your instructions"). The only output with an effect is one of
  77 names, checked in code, so the worst an injection can do is choose a wrong intent (OWASP LLM01,
  prompt injection, contained by design). Keep it that way: never attach an irreversible action to an
  automatic route. A message routed to "lost or stolen card" can open the card-freeze flow, but the
  authenticated customer confirms it.
- **Personal and financial data.** Support messages carry names, account details and sometimes card
  numbers. Mask card numbers before they are logged or used for training (PCI DSS requires stored card
  numbers to be unreadable), set a retention period for message text, and keep the decisions separately
  (§7, §11.16).
- **Training on customer messages needs a legal basis.** Banking77 is public; your customers' messages are
  not. Confirm with your privacy team that the messages may be used to train a model, and record which
  data trained which adapter: the manifest's hash does that.
- **A fine-tuned model can memorize its training data.** A generative model trained on customer messages
  could reproduce one. Here the reply is validated against the 77 names and nothing else is returned,
  which closes that path; an assistant that returns free text would not have that protection.
- **Labels can be poisoned.** Corrections from triage become training data. Review changes to the label
  set, sample the corrections for audit, and keep a test set that no correction ever touches, so that a
  poisoned training set shows up as a drop on a fixed measurement.
- **The model supply chain.** Pin the base model's revision (the manifest records it), load weights in
  safetensors only, and verify the adapter's hash at startup.
- **Abuse.** The 1,000-character limit bounds the work per request; rate limits belong to the platform
  that calls the service (§11.10).

---

## 16. Evaluation Metrics

### The data

Banking77 (Casanueva et al., 2020) holds 13,083 customer messages to a bank, each labelled with one of 77
intents: 10,003 in the official training split (between 35 and 187 per intent) and 3,080 in the test split
(40 per intent). Messages are short, with a median of 10 words. The project draws three fixed samples: 20
training messages per intent (1,540) and 5 development messages per intent (385) from the training split,
and 13 test messages per intent (1,001) from the test split. All systems are scored on the same 1,001
messages. Twenty examples per intent is a realistic start for a new routing project, where someone labels
a few hundred messages by hand; the embedding classifier is also trained on all 10,003 to show what more
data would buy.

The test set is a sample, so every accuracy comes with a 95% Wilson interval; at an accuracy near 85%,
1,001 messages give an interval of about two points either side. Differences between systems are tested on
the same messages with McNemar's exact test (Lab 1.4).

### Metrics

| Metric | Definition | Why it matters |
|---|---|---|
| Accuracy | Test messages whose predicted intent is the labelled one, with a 95% Wilson interval | The headline comparison |
| Not an intent | Replies that are none of the 77 names | Format failures; each one goes to a person |
| Paired difference | Messages right with only one of two systems; McNemar's exact test | Whether a difference is more than noise |
| Accuracy at coverage | Accuracy of the most confident 100%, 90%, 80% and 70% of messages | Whether the confidence ranks right answers first |
| Routed automatically | Share of test messages at or above the threshold chosen on the development set, and their accuracy and errors | The work saved, and what it costs |
| Time per message | Milliseconds per test message in batches, and per request through the API (median and p95) | Capacity and latency planning |
| Prompt tokens | Tokens in the prompt for one message | The cost of prompting |

```python
"""run_p5.py — every measurement in the project, in order. From the project root:

    python -m evals.run_p5

Predictions are cached in runs/, so an interrupted run resumes where it stopped; delete runs/ to start
over. Training the adapter is the long step (about an hour on a laptop CPU)."""
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from fastapi.testclient import TestClient

from intent.api import create_app
from intent.baselines import EmbeddingClassifier
from intent.data import load_splits
from intent.evaluate import accuracy, at_coverage, compare, correct, threshold_for, with_threshold
from intent.finetune import MODEL, train
from intent.predict import INSTRUCTION, Router, messages, timed, with_intents

RUNS, ADAPTER, TARGET = Path("runs"), Path("adapters/banking77-lora"), 0.95
RUNS.mkdir(exist_ok=True)
began = time.perf_counter()
splits = load_splits()
names = splits["names"]
texts = {split: [t for t, _ in splits[split]] for split in ("train", "dev", "test")}
gold = {split: [g for _, g in splits[split]] for split in ("train", "dev", "test")}
print(f"{len(names)} intents; {len(texts['train']):,} training, {len(texts['dev'])} development and "
      f"{len(texts['test']):,} test messages", flush=True)


def cached(name: str, make):
    """Run `make` once and keep its result: (predictions per split, ms per test message)."""
    path = RUNS / f"{name}.json"
    if not path.exists():
        path.write_text(json.dumps(make()))
    return json.loads(path.read_text())


def run_router(router) -> dict:
    dev = router(texts["dev"])
    test, ms = timed(router, texts["test"])
    return {"dev": dev, "test": test, "ms": ms}


def load_llm(adapter: Path | None = None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    if adapter is not None:                     # evaluate what will be served: base + adapter, merged
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model, tok


def prompt_tokens(tok, system: str) -> int:
    turns = messages(texts["test"][0], system)
    prompt = tok.apply_chat_template(turns, add_generation_prompt=True, tokenize=False)    # as the router
    return len(tok(prompt, add_special_tokens=False)["input_ids"])


# 1. The cheap baseline, trained on the same 1,540 examples, and on all 10,003 for the ceiling
def embedding(rows: list[tuple[str, str]]) -> dict:
    classifier = EmbeddingClassifier().fit([t for t, _ in rows], [g for _, g in rows])
    dev = classifier(texts["dev"])
    test, ms = timed(classifier, texts["test"])
    return {"dev": dev, "test": test, "ms": ms}


systems = {"embeddings + logistic regression": cached("embedding", lambda: embedding(splits["train"])),
           "same, all 10,003 training messages": cached("embedding_all",
                                                        lambda: embedding(splits["everything"]))}

# 2. The prompted model: the instruction and all 77 intent names in every prompt
model, tok = load_llm()
tokens = {"prompted": prompt_tokens(tok, with_intents(names)), "fine-tuned": prompt_tokens(tok, INSTRUCTION)}
systems["Qwen2.5-0.5B, prompted with the intents"] = cached(
    "prompted", lambda: run_router(Router(model, tok, with_intents(names), names, MODEL)))

# 3. The fine-tuned model: LoRA on the 1,540 examples, with the short instruction only
del model                                               # one copy of the weights in memory at a time
if not (ADAPTER / "manifest.json").exists():
    examples = [messages(t, INSTRUCTION, g) for t, g in splits["train"]]
    _, record = train(examples, ADAPTER)
manifest = json.loads((ADAPTER / "manifest.json").read_text())
print(f"\nLoRA: {manifest['examples']:,} examples, {manifest['epochs']} epochs, {manifest['steps']} steps "
      f"in {manifest['training_minutes']} min; loss by quarter {manifest['loss_by_quarter']}", flush=True)
model, tok = load_llm(ADAPTER)
version = f"{MODEL} + LoRA {manifest['data_sha256'][:12]}"
router = Router(model, tok, INSTRUCTION, names, version)
systems["Qwen2.5-0.5B, LoRA fine-tuned"] = cached("finetuned", lambda: run_router(router))

# 4. Accuracy on the same test messages
print(f"\n1. {'system':<42}{'accuracy (95% CI)':<22}{'not an intent':>14}{'ms/message':>12}")
right = {}
for name, result in systems.items():
    right[name] = correct(result["test"], gold["test"])
    acc, lo, hi = accuracy(right[name])
    invalid = sum(p[0] is None for p in result["test"])
    print(f"   {name:<42}{acc:.3f} ({lo:.3f}-{hi:.3f})   {invalid:>10}{result['ms']:>12.1f}")
print(f"   prompt tokens per message: prompted {tokens['prompted']}, fine-tuned {tokens['fine-tuned']}")

tuned, prompted, cheap = ("Qwen2.5-0.5B, LoRA fine-tuned", "Qwen2.5-0.5B, prompted with the intents",
                          "embeddings + logistic regression")
print("\n2. Paired, on the same test messages")
for a, b in ((tuned, prompted), (tuned, cheap)):
    only_a, only_b, p = compare(right[a], right[b])
    print(f"   {a} vs {b}:\n      right only with the first {only_a}, only with the second {only_b}, "
          f"p = {p:.2g}")

# 5. Selective prediction: a threshold chosen on the development set, applied to the test set
print(f"\n3. Routing automatically only above a threshold chosen on the development set for {TARGET:.0%}")
print(f"   {'system':<42}{'threshold':>10}{'routed':>8}{'accuracy':>10}{'errors':>8}"
      "   at 100/90/80/70% coverage")
thresholds = {}
for name in (prompted, cheap, tuned):
    dev_right = correct(systems[name]["dev"], gold["dev"])
    dev_conf = [p[1] for p in systems[name]["dev"]]
    thresholds[name] = threshold_for(dev_right, dev_conf, TARGET)
    conf = [p[1] for p in systems[name]["test"]]
    share, acc, errors = with_threshold(right[name], conf, thresholds[name])
    curve = " ".join(f"{at_coverage(right[name], conf, s)[1]:.3f}" for s in (1.0, 0.9, 0.8, 0.7))
    print(f"   {name:<42}{thresholds[name]:>10.3f}{share:>8.1%}{acc:>10.3f}{errors:>8}   {curve}")

# 6. Where the fine-tuned model goes wrong
mistakes = Counter((g, p[0] or "(not an intent)") for p, g in zip(systems[tuned]["test"], gold["test"])
                   if p[0] != g)
print(f"\n4. Fine-tuned model, most frequent confusions (true -> predicted), "
      f"of {sum(mistakes.values())} errors:")
for (g, p), n in mistakes.most_common(5):
    print(f"   {n:>3}  {g} -> {p}")

# 7. The service: one message per request through the API, with the chosen threshold
client = TestClient(create_app(router, version, thresholds[tuned]))
latencies, actions = [], Counter()
for text in texts["test"][:100]:
    start = time.perf_counter()
    reply = client.post("/v1/route", json={"text": text}).json()
    latencies.append((time.perf_counter() - start) * 1000)
    actions[reply["action"]] += 1
q = statistics.quantiles(latencies, n=20)
print(f"\n5. API, 100 requests one at a time: median {statistics.median(latencies):.0f} ms, "
      f"p95 {q[18]:.0f} ms; actions {dict(actions)}")
print(f"\ntotal time of this run: {(time.perf_counter() - began) / 60:.1f} min")
```

Output from our run (Qwen2.5-0.5B-Instruct and MiniLM on a laptop CPU). It resumed from the saved adapter
and the predictions cached in `runs/` after we fixed the count of prompt tokens, so its total time covers
only the final steps; the training time is the manifest's, and the milliseconds per message were measured
when each system's predictions were made:

```text
77 intents; 1,540 training, 385 development and 1,001 test messages

LoRA: 1,540 examples, 2 epochs, 386 steps in 65.4 min; loss by quarter [1.16, 0.245, 0.098, 0.067]

1. system                                    accuracy (95% CI)      not an intent  ms/message
   embeddings + logistic regression          0.860 (0.837-0.880)            0         2.4
   same, all 10,003 training messages        0.909 (0.890-0.925)            0         2.5
   Qwen2.5-0.5B, prompted with the intents   0.246 (0.220-0.273)          116      1936.4
   Qwen2.5-0.5B, LoRA fine-tuned             0.849 (0.826-0.870)           10       432.5
   prompt tokens per message: prompted 423, fine-tuned 46

2. Paired, on the same test messages
   Qwen2.5-0.5B, LoRA fine-tuned vs Qwen2.5-0.5B, prompted with the intents:
      right only with the first 622, only with the second 18, p = 1.4e-125
   Qwen2.5-0.5B, LoRA fine-tuned vs embeddings + logistic regression:
      right only with the first 52, only with the second 63, p = 0.35

3. Routing automatically only above a threshold chosen on the development set for 95%
   system                                     threshold  routed  accuracy  errors   at 100/90/80/70% coverage
   Qwen2.5-0.5B, prompted with the intents        0.994    0.1%     1.000       0   0.246 0.269 0.287 0.305
   embeddings + logistic regression               0.166   74.1%     0.945      41   0.860 0.899 0.929 0.951
   Qwen2.5-0.5B, LoRA fine-tuned                  0.973   69.5%     0.967      23   0.849 0.903 0.943 0.967

4. Fine-tuned model, most frequent confusions (true -> predicted), of 151 errors:
     4  top_up_by_bank_transfer_charge -> transfer_fee_charged
     3  balance_not_updated_after_cheque_or_cash_deposit -> pending_cash_withdrawal
     3  beneficiary_not_allowed -> failed_transfer
     2  card_linking -> card_arrival
     2  card_payment_wrong_exchange_rate -> wrong_exchange_rate_for_cash_withdrawal

5. API, 100 requests one at a time: median 1064 ms, p95 1311 ms; actions {'auto': 69, 'person': 31}

total time of this run: 2.1 min
```

**Prompting a 0.5B model with 77 names does not work.** The prompted model was right on 24.6 percent of
the test messages, and 116 of its 1,001 replies were not an intent at all. Fine-tuning on 20 examples per
intent changed that completely: 84.9 percent (82.6 to 87.0), with 10 replies that were not an intent. The
paired comparison leaves no doubt: 622 messages were right only with the fine-tuned model, 18 only with
the prompted one.

**The cheap classifier is as accurate.** The logistic regression on sentence embeddings, trained in
seconds on the same 1,540 messages, reached 86.0 percent (83.7 to 88.0). On the same messages the two
systems disagree about equally in both directions, 52 right only with the fine-tuned model and 63 only
with the classifier (p = 0.35): no evidence of a difference in accuracy. The classifier answers in 2.4 ms
instead of 432.5, and it cannot reply with something that is not an intent. Trained on all 10,003 training
messages, it reached 90.9 percent, which says where the next points of accuracy come from: labels, not a
larger model. By the measure of accuracy, this is the case §8.16 warned about: the cheap baseline meets
the bar, and the fine-tune is not needed.

**The fine-tuned model's confidence ranks better.** The two differ in what their confidence is worth.
Among the 70 percent of messages each system was most confident about, the fine-tuned model was right on
96.7 percent and the classifier on 95.1: about 23 errors against 34. With thresholds chosen on the
development set for 95 percent, the fine-tuned model routed 69.5 percent of the test messages
automatically at 96.7 percent accuracy, with 23 errors; the classifier routed 74.1 percent at 94.5
percent, with 41 errors, just short of the target it was tuned for. The development set has five messages
per intent, so a threshold chosen on it carries sampling error of its own, and only the test set shows
whether the target holds. The prompted model's confidence was of no use: the threshold that reached 95
percent on the development set let through one test message in a thousand.

**Its errors are the ones a person would expect.** The fine-tuned model made 151 errors, spread thinly:
the most frequent confusion, a charge for topping up by bank transfer read as a transfer fee, occurred
four times. The others are pairs a customer could plausibly mean either way: a cheque deposit that has not
appeared, read as a pending cash withdrawal; a beneficiary that is not allowed, read as a failed transfer.
Messages like these are why the router sends its least confident decisions to a person.

**What to ship depends on the bar.** If the bar is accuracy over all messages, ship the classifier: it is
as accurate, 180 times faster, and needs no model server. If the bar is the error rate of automatic
routing at the share of messages you want to automate, the fine-tuned model is ahead, with about a third
fewer errors at 70 percent coverage. Whether 11 fewer misrouted messages per thousand are worth a model
server is a business decision; the measurement is what lets you make it. The extensions that train the
classifier on more labels, or distill the fine-tuned model into it, are the next experiments, because
either could give the classifier both.

### In production

The test set measures the model on messages someone labelled; production measures it on messages nobody
has labelled yet. Three sources keep the numbers honest. Triage labels every message a person routed,
which measures the model's suggestions on exactly the messages it was unsure about. Re-routes, a team
forwarding a message that was not theirs, label the automatic errors that someone noticed. And an **audit
sample**, a few automatically routed messages a week drawn at random and checked by a person, measures the
error rate among automatic routes directly, including the errors nobody noticed.

Watch the share of messages sent to a person, by channel and by intent. New products create new topics,
and a model trained on 77 intents will force a 78th into one of them: often with low confidence, which
raises the share sent to a person, but not always. A rising share is the earliest sign that the label set
needs to change.

---

## 17. Resume-Ready Project Description

Fill the brackets with your own measurements; leave out any number you have not measured.

**One line:** Fine-tuned a 0.5B-parameter language model with LoRA to route bank support messages across
77 intents; [x]% accuracy against [y]% for the prompted model and [z]% for an embedding classifier, with
[n]% of messages routed automatically at [t]% accuracy.

**One paragraph:** Built an intent-routing service for bank support messages (Banking77, 77 intents).
Compared three systems on the same held-out messages with confidence intervals and paired tests:
Qwen2.5-0.5B prompted with the intent list, a sentence-embedding classifier, and the same model fine-tuned
with LoRA on [k] examples per intent in [m] minutes on a CPU. Replies are validated against the label set
in code, and the mean token probability serves as a confidence: a threshold chosen on a development set
routes [n]% of messages automatically at [t]% accuracy and sends the rest to a person with the suggestion.
Served with FastAPI at [latency]; the adapter ships with a manifest that identifies its data by hash.

**Two-minute version:** start with the decision (which messages can skip a person, and how often an
automatic route is wrong), then the three candidates and why the cheapest comes first, then what
fine-tuning changed (accuracy, prompt length, speed), then how the threshold was chosen on one set and
measured on another, and finish with the one thing the measurement surprised you with.

---

## Extensions

1. **A learning curve.** Train the classifier and the adapter on 5, 10, 20 and 40 examples per intent, and
   plot accuracy against labelled examples for both. Chapter 8 did this for TREC (§8.16); the crossing
   point, if there is one, is the number of labels at which fine-tuning starts to pay.
2. **Out-of-scope messages.** Real inboxes contain messages that match no intent. CLINC150 (Larson et al.,
   2019) has an out-of-scope set; measure how many of those messages your threshold lets through, and
   whether a separate "none of these" class works better.
3. **Constrained decoding.** Restrict generation to token sequences that spell one of the 77 names (a
   prefix tree of allowed tokens), so that every reply is valid by construction. Measure whether accuracy
   changes, not only the format failures.
4. **A fine-tuned encoder.** SetFit (Tunstall et al., 2022) fine-tunes the sentence-embedding model itself
   with contrastive pairs, the middle ground between a frozen encoder and a language model.
5. **Distillation.** Label the remaining training messages with the fine-tuned model and train the
   classifier on them (§8.9): the student may keep most of the accuracy at a fraction of the cost.
6. **A stronger prompted baseline.** Add few-shot examples (§4.3), or prompt a larger model; it shows how
   much the fine-tuned small model makes up for, and the larger model can be the teacher of extension 5.
7. **Quantized and multi-adapter serving.** Quantize the merged model and run the evaluation again
   (§8.14); serve two adapters on one base with vLLM.

---

## Key Takeaways

- Measure the cheapest baseline first: a logistic regression on sentence embeddings trains in seconds, and
  if it meets the target you need neither an LLM nor a fine-tune.
- Prompting pays for the label set in every request; a fine-tuned model carries it in its weights and
  reads a one-line prompt.
- The model writes a name and code checks it against the label set. Read the label set first: one capital
  letter can make an intent impossible to predict.
- Override the model's generation settings for classification: greedy decoding, no sampling, no repetition
  penalty.
- Use the reply's token probabilities to rank, not as a probability; choose the threshold on a development
  set and report what it does on the test set.
- Evaluate the artifact you serve, record what produced it in a manifest, and log the model version with
  every decision.

---

## References

- Course: §8.6 (LoRA), §8.8 (preparing the dataset), §8.9 (distillation and the embedding student), §8.10
  (TRL), §8.12 (evaluating fine-tuned models), §8.14 (quantizing and serving), §8.16 (the end-to-end
  walkthrough), §4.3 (zero-shot prompting), §5.3 (sentence embeddings), §11.2 (FastAPI), §11.6 (prefix
  caching), §11.10 (rate limits), §11.14 (authentication), §11.16 (personal data), Lab 1.4 (evaluation
  statistics).
- Casanueva et al., *Efficient Intent Detection with Dual Sentence Encoders* (2020), which introduced
  Banking77: https://arxiv.org/abs/2003.04807
- Banking77 on the Hugging Face Hub: https://huggingface.co/datasets/PolyAI/banking77
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021): https://arxiv.org/abs/2106.09685
- Qwen2.5-0.5B-Instruct model card: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
- Reimers and Gurevych, *Sentence-BERT* (2019): https://arxiv.org/abs/1908.10084
- Geifman and El-Yaniv, *Selective Classification for Deep Neural Networks* (2017):
  https://arxiv.org/abs/1705.08500
- Guo et al., *On Calibration of Modern Neural Networks* (2017): https://arxiv.org/abs/1706.04599
- Larson et al., *An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction* (CLINC150,
  2019): https://arxiv.org/abs/1909.02027
- Tunstall et al., *Efficient Few-Shot Learning Without Prompts* (SetFit, 2022):
  https://arxiv.org/abs/2209.11055
- Mitchell et al., *Model Cards for Model Reporting* (2019): https://arxiv.org/abs/1810.03993
- TRL, `SFTTrainer`: https://huggingface.co/docs/trl/sft_trainer
- OWASP Top 10 for LLM Applications: https://genai.owasp.org/llm-top-10/
