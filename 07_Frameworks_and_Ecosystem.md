# Chapter 7 — Frameworks and the AI Development Ecosystem

> **Level 7 of 12** · Estimated time: 1–1.5 weeks (12–15 hours, plus about an hour of runtime) ·
> Prerequisites: Chapter 4 (structured output, tool calling, prompt evaluation), Chapter 5 (embeddings,
> rerankers), Chapter 6 (the RAG pipeline and its evaluation)
> **What you will build:** an OpenAI-compatible server for a local model, with tool calls and
> JSON-schema output; one RAG application written six ways (the OpenAI SDK alone, LangChain, LlamaIndex,
> Haystack and Pydantic AI in two output modes) and measured on answers, requests, tokens, import time,
> dependencies and code size; a provider-agnostic layer with fallback; a LangChain agent with middleware
> and memory; a LangGraph pipeline that checks its own citations and retries; and production patterns for
> Hugging Face Transformers, Datasets and Sentence Transformers.

---

## Chapter at a Glance

Every GenAI application talks to a model through some library, and the choice of library shapes the code
you will maintain for years. There are three layers to choose from:

- **Provider SDKs** (the OpenAI and Anthropic Python SDKs) are thin, typed clients for one API each. They
  handle authentication, retries, streaming and response parsing, and nothing else.
- **Abstraction layers** (LiteLLM, or fifty lines of your own) give many providers one call shape, so that
  you can switch models, fail over and track cost without touching application code.
- **Frameworks** (LangChain and LangGraph, LlamaIndex, Haystack, Pydantic AI) add the parts of an
  application around the model call: prompt templates, retrievers and document stores, tool loops, agents,
  memory, state machines, tracing hooks and hundreds of integrations.

Below all three sit the **model libraries** of Hugging Face: Transformers runs open-weight models,
Datasets manages the data you evaluate and train on, and Sentence Transformers produces the embeddings
and reranking scores of Chapters 5 and 6.

The question this chapter answers is not "which framework is best" but **what each one costs and what it
buys you**, so that you can decide per project and defend the decision in a design review. A framework
buys integrations, conventions and speed of first delivery. It costs dependencies, abstraction you must
debug through, behavior you did not write (including prompt text and extra requests), and upgrade work
when its API changes. Section 7.14 measures these costs for one application written six ways.

**The experimental setup.** Every listing that calls a model runs against a local, OpenAI-compatible
server (§7.2) that serves `Qwen/Qwen2.5-0.5B-Instruct` on a laptop CPU with greedy decoding. Identical
requests therefore produce identical answers, so any difference between two frameworks comes from what
they send, and the server records every request so that we can see exactly what that is. Listings that
need a hosted API (the OpenAI Responses API and the Anthropic SDK) were tested offline against mock
transports that check every request the code sends and replay the documented response shapes; running
them for real needs an API key and costs a few cents.

**Learning objectives.** By the end of this chapter you will be able to:

1. Place any GenAI library in the ecosystem's layers, and decide when a framework is worth its cost and
   when the provider SDK is enough.
2. Use the OpenAI and Anthropic SDKs in production: timeouts, retries, streaming, structured output, tool
   calls, prompt caching and typed errors.
3. Build a thin provider-agnostic layer with fallback, and know when LiteLLM does the job instead.
4. Build the same application with LangChain, LlamaIndex, Haystack and Pydantic AI, plugging your own
   retriever into each, and inspect what each framework actually sends to the model.
5. Use LangGraph for explicit, checkpointed control flow, and recognize when a graph is better than a
   chain or an agent loop.
6. Use Hugging Face Transformers, Datasets and Sentence Transformers correctly in services: padding,
   pinning, caching, prompts and evaluation splits.
7. Apply production patterns (testing without a model, version pinning, observability, configuration)
   and avoid the common framework anti-patterns.

### Priority map

| Topic | Priority | Interview relevance |
|-------|----------|---------------------|
| Framework or no framework: the decision and its costs | **CORE** | High |
| OpenAI SDK (Chat Completions, Responses API) | **CORE** | High |
| Anthropic SDK (Messages API, tools, caching) | **CORE** | High |
| A provider-agnostic layer; LiteLLM | **CORE** | High |
| LangChain (runnables, structured output, agents, middleware) | **CORE** | High |
| LangGraph (overview; Chapter 9 goes deep) | **CORE** | High |
| LlamaIndex | **ADVANCED** | Medium |
| Haystack | **ADVANCED** | Medium |
| Pydantic AI | **ADVANCED** | Medium |
| Hugging Face Transformers in applications | **CORE** | Medium |
| Hugging Face Datasets | **CORE** | Medium |
| Sentence Transformers in applications | **CORE** | Medium |
| Production patterns and anti-patterns | **CORE** | High |

The priorities and interview relevance ratings are editorial judgments. Interviewers rarely test a
framework's API; they ask why you chose it, what it hid from you, and how you tested and debugged the
result.

---

## How to Study This Chapter

**The big picture.** Every framework in this chapter ends in the same place: an HTTP request to a model
server, carrying messages, maybe a tool list or a JSON schema, and a few parameters. A framework is code
that builds that request for you. It saves typing and brings integrations, and it also makes choices you
did not write down. The chapter's one habit to learn is to **read the request your code actually sends**;
almost every surprising result in the chapter was explained that way.

| Part | Sections | The question it answers |
|---|---|---|
| The decision | §7.1 | Do I need a framework at all, and which layer of the stack am I choosing? |
| The wire formats | §7.2–7.5 | What do the OpenAI and Anthropic APIs really look like, and how do I hide the differences? |
| Orchestration frameworks | §7.6–7.10 | What do LangChain, LangGraph, LlamaIndex, Haystack and Pydantic AI each do best? |
| Model libraries | §7.11–7.13 | How do I run Hugging Face models, datasets and embedders safely inside an application? |
| The evidence and the rules | §7.14–7.15 | What changes when only the framework changes, and how do I use any framework well? |

**A reading path in two passes.**

| Pass | Read closely | Skim | Goal | Time |
|---|---|---|---|---|
| 1 — Foundations | §7.1, 7.2, 7.3, 7.4, 7.14, 7.15 | Listing internals of §7.2's server | Call any model directly, wrap providers, and decide when a framework is worth it | 6–7 h |
| 2 — The frameworks | §7.5–7.13 | The frameworks you will not use soon | Read and write code in each framework, and know its traps | 6–8 h |

If you are short of time, read §7.1, §7.14 and §7.15 first: they hold the chapter's argument. For
interviews, §7.1 (framework or not), §7.4 (provider abstraction and fallback), §7.7 (when to use a graph)
and §7.15 (production patterns) come up most.

**What to run.** Most listings call the local OpenAI-compatible server of §7.2 (`openai_local.py`, started
with `uvicorn openai_local:app --port 8001`), so start it once and keep it running. Each listing then
takes from seconds to a few minutes on a laptop CPU, except `five_ways.py`, which answers 50 questions
six times and took about 40 minutes. `hf_transformers.py`, `hf_datasets.py` and `st_search.py` run their
models in-process and need no server.

**Jargon buster.**

| Term | Plain meaning |
|---|---|
| Wire format | The exact JSON shape of a request and response on the network (Chat Completions, Responses, Messages) |
| OpenAI-compatible server | Any server (vLLM, Ollama, llama.cpp, our `openai_local.py`) that accepts OpenAI's request format |
| `tool_choice` | Who decides whether a tool is called: the model (`auto`) or your code (`required`, a named tool) |
| Structured output | Asking the model for JSON that must match a schema; constrained decoding enforces the shape |
| `finish_reason` / `stop_reason` | Why generation stopped: done, out of tokens (`length`), or a tool call |
| Provider-agnostic layer | Your own small module that makes every model look the same to the rest of your code |
| Fallback, router | Try another model when one fails / pick a model per request by a rule |
| Runnable (LangChain) | Anything with `invoke`, `batch` and `stream`; chains are runnables joined by the pipe operator |
| Middleware (LangChain) | A hook that sees every model and tool call of an agent: logging, limits, redaction |
| Checkpointer (LangGraph) | Saves the workflow state after every step, giving memory, resumption and replay |
| Component, pipeline (Haystack) | A typed processing step / a validated graph of steps that can be saved as YAML |
| Dependencies (Pydantic AI) | Typed run-time context (user, database) that tools receive from your code, not from the model |
| Revision pinning | Loading a model or dataset at a fixed commit so that it cannot change under you |
| Fingerprint (Datasets) | A hash of data plus transformation, used to cache results and skip recomputation |
| Query prompt (Sentence Transformers) | The instruction prefix some embedding models expect before a query |
| Escape hatch | A way to reach the raw request and response when the framework's abstraction is not enough |

---

## 7.1 The Landscape, and When to Use No Framework

> **In plain words.** The Python AI ecosystem is a stack of layers: provider SDKs at the bottom, optional
> abstraction layers and frameworks in the middle, and your application on top. Only the bottom layer is
> unavoidable, because every request ends as an HTTP call to a model server. A framework is a trade: it
> saves you code and brings integrations, and it adds dependencies, defaults you did not choose and an API
> you must keep up with. This section helps you decide when the trade is worth it.

### Four layers

```mermaid
flowchart TB
    subgraph APP["Your application"]
        direction LR
        A1["API, auth, data,<br/>business rules"]
    end
    subgraph FW["Frameworks (optional)"]
        direction LR
        F1["LangChain"] ~~~ F2["LangGraph"] ~~~ F3["LlamaIndex"] ~~~ F4["Haystack"] ~~~ F5["Pydantic AI"]
    end
    subgraph AB["Abstraction layer (optional)"]
        direction LR
        B1["LiteLLM"] ~~~ B2["your own<br/>provider layer"]
    end
    subgraph SDK["Provider SDKs and wire formats"]
        direction LR
        S1["OpenAI SDK<br/>(Chat Completions,<br/>Responses)"] ~~~ S2["Anthropic SDK<br/>(Messages)"] ~~~ S3["OpenAI-compatible<br/>servers: vLLM,<br/>Ollama, llama.cpp"]
    end
    subgraph HF["Model libraries (local models)"]
        direction LR
        H1["Transformers"] ~~~ H2["Datasets"] ~~~ H3["Sentence<br/>Transformers"]
    end
    APP --> FW
    FW --> AB
    AB --> SDK
    SDK --> HF
```

*Figure 7.1 — The layers of the GenAI Python ecosystem. Each layer is optional except the wire format at
the bottom: every request ends up as an HTTP call to a model server or a function call into a local
model.*

Read the figure from the bottom. **Model libraries** run open-weight models in your own process or
behind your own server; Chapter 3 used Transformers to load, quantize and serve models, and Chapters 5
and 6 used Sentence Transformers for every embedding and reranking score. **Provider SDKs** speak one wire
format each. Two formats dominate: OpenAI's Chat Completions format, which almost every open-source
server (vLLM, Ollama, llama.cpp, LM Studio, Text Generation Inference) and most gateways also accept, and
Anthropic's Messages format; OpenAI's newer Responses API is a third. An **abstraction layer** translates
one call shape into many wire formats, so that the model becomes a configuration value. **Frameworks**
build application components on top: prompt templates, document loaders and retrievers, tool loops,
agents, memory, workflow graphs and integrations with vector stores and tracing services.

The arrows point down only. An application can call an SDK directly, and a framework can call a local
model without any SDK in between. The question is how many layers your application needs.

### What frameworks buy, and what they cost

A framework is worth its cost when it replaces code you would otherwise write, test and maintain:

- **Integrations.** Loaders for dozens of file formats and SaaS sources, clients for every vector store,
  rerankers, tracing backends. If your system touches many of them, this is the largest saving.
- **Conventions.** A shared vocabulary (runnables, nodes, components, agents) and structure, which helps
  a team of several engineers write code that looks alike.
- **Solved problems.** Streaming, parallel tool calls, structured-output retries, conversation memory and
  checkpointed workflows are fiddly to get right; a mature framework has met the edge cases.
- **Tooling.** Tracing and evaluation services built for one framework (LangSmith for LangChain and
  LangGraph, Logfire for Pydantic AI) work with almost no setup.

It costs you in four ways:

- **Hidden behavior.** A framework decides how a structured output is requested, adds its own prompt
  text, retries, and sometimes makes extra requests. Section 7.14 shows that two frameworks given the same
  task sent different requests.
- **Indirection.** When an answer is wrong, you debug through the framework's abstractions to find the
  prompt that was actually sent. A stack trace through ten layers of runnables is slower to read than one
  function.
- **Dependencies.** Each framework brings its own dependency tree, which grows your container image,
  your cold-start time and the surface for version conflicts and supply-chain risk.
- **Churn.** These libraries move fast. LangChain's 1.0 release in 2025 moved most of the old API into a
  separate `langchain-classic` package; LlamaIndex and Haystack have each split their integrations into
  dozens of separately versioned packages. Every upgrade is work, and pinned versions age.

### When to use no framework

The provider SDK plus your own small modules is the better choice when most of these hold:

- The application makes a **handful of model calls** per request in a fixed order (classification,
  extraction, a RAG answer, a summary), not open-ended tool loops.
- You use **one or two providers**, and your retrieval layer is your own (a database query, an existing
  search service).
- **Latency, cost and auditability** matter enough that you want to see every token you send.
- The team will **maintain the code for years** and prefers code it can read to an API it must track.

Choose a framework when the integrations it brings are ones you need, when you build agents with many
tools, branching and human approval (where LangGraph's persistence and interrupts save real work, §9.11),
or when a team needs a shared structure more than minimal code. Two rules apply either way: **keep your
business logic out of framework classes**, so that it survives a change of framework, and **make the
prompt and the request visible**, through logging or tracing, whichever library sends them.

| Your situation | A sensible default |
|---|---|
| A few fixed LLM calls inside an existing service | Provider SDK + Pydantic models + your own retriever |
| The same code against several providers, with fallback and cost tracking | Your own thin layer (§7.4), or LiteLLM (§7.5) |
| A RAG system over many document types and sources | LlamaIndex or Haystack for ingestion and retrieval; any generation layer |
| An agent with tools, state, branching and human approval | LangGraph (§7.7, Chapter 9) |
| Typed agents and outputs in a FastAPI-style codebase | Pydantic AI (§7.10) |
| Prototyping many integrations quickly | LangChain (§7.6) |
| Open-weight models in your own process | Transformers (§7.11), or a serving engine with an OpenAI-compatible API (§3.11) |

The table states defaults, not rules. The rest of the chapter gives you the evidence to deviate from it.

> [!IMPORTANT]
> **Interview focus:** "Would you use LangChain for this?" is a common follow-up in system-design
> interviews. A strong answer weighs integrations and team conventions against hidden prompts,
> dependency weight and upgrade churn, and says how you would keep the request visible (tracing, request
> logging) and the business logic portable whichever you choose.

> **Key takeaways**
> - Use **no framework** (provider SDK, Pydantic models and your own modules) when you make a few fixed
>   model calls per request, use one or two providers, own your retrieval, and need to see every token.
> - Use a **framework** when you need its integrations, when you build agents with many tools, branching
>   and human approval (LangGraph), or when a team needs shared structure more than minimal code.
> - Either way, keep business logic out of framework classes so it survives a change of framework, and
>   make every request visible through logging or tracing.

---

## 7.2 The OpenAI SDK and the OpenAI-Compatible Wire Format

> **In plain words.** OpenAI's request format has become the common language of model servers: vLLM,
> Ollama, llama.cpp and this chapter's own local server all accept it, so code written against the OpenAI
> SDK can talk to many models by changing a base URL. This section builds such a server for a local model,
> then uses the SDK for plain calls, streaming, structured output, tool calls and error handling, and
> finds out how small details of a request change what a model does.

### One format, many servers

OpenAI's **Chat Completions** format (`POST /v1/chat/completions` with a list of `messages`) has become
the lingua franca of model serving. vLLM, Ollama, llama.cpp's server, LM Studio, Text Generation
Inference, Azure OpenAI, most hosted open-model providers and most gateways accept it, so the `openai`
Python package is also the client for all of them: change `base_url` and `api_key`, and the same code
talks to a different server. OpenAI's own newer **Responses API** (`POST /v1/responses`) adds
server-side conversation state, built-in tools and reasoning items; it is OpenAI's recommended API for new
projects on its platform, while Chat Completions remains the portable choice.

Because the format is shared, you can run every listing in this chapter against a model on your own
machine. The server below wraps the Qwen model of Chapter 6 in the subset of the Chat Completions API that
the frameworks of this chapter use: plain and streamed text, tool calls, and JSON-schema output. In
production you would use a serving engine (§3.11) such as vLLM or llama.cpp, which implement the same
features with batching and far better throughput; this one is short enough to read, and it records every
request it receives, which §7.14 needs.

```python
"""openai_local.py — an OpenAI-compatible chat endpoint around a local model, with tools and JSON schemas.

Run:  uvicorn openai_local:app --port 8001      (set REQUEST_LOG=requests.jsonl to record every request)
Decoding is always greedy, so the same request gives the same answer; the requested temperature is ignored.
"""
import json
import os
import re
import threading
import time
import uuid

import outlines
import torch
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from outlines.types import JsonSchema
from starlette.concurrency import run_in_threadpool
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = os.environ.get("LOCAL_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
REQUEST_LOG = os.environ.get("REQUEST_LOG")
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).eval()
steerable = outlines.from_transformers(model, tok)
compiled = {}                                   # one JSON-schema generator per schema, built on first use
lock = threading.Lock()                         # one generation at a time: no batching
GREEDY = {"do_sample": False, "repetition_penalty": 1.0}
eos = model.generation_config.eos_token_id
STOP_IDS = set(eos) if isinstance(eos, list) else {eos}       # tokens that end a reply normally
TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
app = FastAPI()


def text_of(content) -> str:
    """Content arrives as a string, None, or a list of parts; keep the text parts."""
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if part.get("type") == "text")
    return content or ""


def to_template(messages: list[dict]) -> list[dict]:
    """OpenAI wire format -> what the chat template expects (arguments as objects, not JSON strings)."""
    out = []
    for m in messages:
        msg = {"role": "system" if m["role"] == "developer" else m["role"],
               "content": text_of(m.get("content"))}
        if m.get("tool_calls"):
            msg["tool_calls"] = [{"function": {"name": c["function"]["name"],
                                               "arguments": json.loads(c["function"]["arguments"] or "{}")}}
                                 for c in m["tool_calls"]]
        out.append(msg)
    return out


def call_schema(tools: list[dict], choice) -> dict:
    """tool_choice "required" or a named tool: the reply must be one call to an allowed tool."""
    allowed = [t["function"] for t in tools
               if not isinstance(choice, dict) or t["function"]["name"] == choice["function"]["name"]]
    options = [{"type": "object", "required": ["name", "arguments"],
                "properties": {"name": {"const": f["name"]},
                               "arguments": f.get("parameters") or {"type": "object"}}} for f in allowed]
    return options[0] if len(options) == 1 else {"anyOf": options}


def is_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except json.JSONDecodeError:
        return False


def generate(prompt: str, schema: dict | None, max_tokens: int, streamer=None) -> tuple[str, bool]:
    """The generated text, and whether max_tokens cut it off (the finish_reason "length")."""
    with lock:
        if schema is not None:                  # constrained decoding: only tokens the schema allows
            key = json.dumps(schema, sort_keys=True)
            if key not in compiled:
                compiled[key] = outlines.Generator(steerable, JsonSchema(schema))
            text = compiled[key](prompt, max_new_tokens=max_tokens, **GREEDY)
            return text, not is_json(text)      # the schema allows nothing else, so invalid = cut off
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False)
        out = model.generate(**ids, max_new_tokens=max_tokens, streamer=streamer, **GREEDY)
        new = out[0, ids["input_ids"].shape[1]:]
        cut = len(new) >= max_tokens and new[-1].item() not in STOP_IDS
        return tok.decode(new, skip_special_tokens=True), cut


def with_calls(content: str, calls: list[dict]) -> dict:
    return {"role": "assistant", "content": content or None, "tool_calls": [
        {"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
         "function": {"name": c["name"], "arguments": json.dumps(c.get("arguments", {}))}} for c in calls]}


def parse_calls(text: str) -> list[dict]:
    calls = []
    for raw in TOOL_CALL.findall(text):
        try:
            calls.append(json.loads(raw))
        except json.JSONDecodeError:            # a malformed call stays in the text for the client to see
            pass
    return calls


def sse(payload) -> str:
    return f"data: {payload if isinstance(payload, str) else json.dumps(payload)}\n\n"


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}]}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    choice = body.get("tool_choice", "auto")
    tools = body.get("tools") if choice != "none" else None
    fmt = body.get("response_format") or {}
    max_tokens = body.get("max_completion_tokens") or body.get("max_tokens") or 512
    prompt = tok.apply_chat_template(to_template(body["messages"]), tools=tools or None,
                                     add_generation_prompt=True, tokenize=False)
    n_prompt = len(tok(prompt, add_special_tokens=False)["input_ids"])
    if REQUEST_LOG:                             # what the client sent, and how long the prompt really is
        with open(REQUEST_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"prompt_tokens": n_prompt, "body": body}) + "\n")
    rid, created = f"chatcmpl-{uuid.uuid4().hex[:12]}", int(time.time())
    base = {"id": rid, "created": created, "model": MODEL_ID}

    if fmt.get("type") in ("json_schema", "json_object"):
        schema = fmt["json_schema"]["schema"] if fmt["type"] == "json_schema" else {"type": "object"}
        content, cut = await run_in_threadpool(generate, prompt, schema, max_tokens)
        message = {"role": "assistant", "content": content}
    elif tools and choice != "auto":
        raw, cut = await run_in_threadpool(generate, prompt + "<tool_call>\n", call_schema(tools, choice),
                                           max_tokens)
        message = {"role": "assistant", "content": raw} if cut else with_calls("", [json.loads(raw)])
    elif body.get("stream") and not tools:      # plain text, streamed as it is generated
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        result = []                             # (text, cut off?) when the worker finishes
        worker = threading.Thread(target=lambda: result.append(generate(prompt, None, max_tokens, streamer)),
                                  daemon=True)
        worker.start()

        def events():
            pieces = []
            for piece in streamer:
                pieces.append(piece)
                yield sse({**base, "object": "chat.completion.chunk",
                           "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]})
            worker.join()
            yield from finish_events(base, n_prompt, "".join(pieces), body,
                                     "length" if result and result[0][1] else "stop")
        return StreamingResponse(events(), media_type="text/event-stream")
    else:
        text, cut = await run_in_threadpool(generate, prompt, None, max_tokens)
        calls = parse_calls(text) if tools else []
        message = with_calls(TOOL_CALL.sub("", text).strip(), calls) if calls else {"role": "assistant",
                                                                                 "content": text}
    for stop in ([body["stop"]] if isinstance(body.get("stop"), str) else body.get("stop") or []):
        if message.get("content") and stop in message["content"]:
            message["content"] = message["content"].split(stop)[0]
    n_out = len(tok(message.get("content") or json.dumps(message.get("tool_calls")))["input_ids"])
    finish = "tool_calls" if message.get("tool_calls") else "length" if cut else "stop"
    usage = {"prompt_tokens": n_prompt, "completion_tokens": n_out, "total_tokens": n_prompt + n_out}
    if not body.get("stream"):
        return {**base, "object": "chat.completion", "usage": usage,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}]}

    def replay():                               # tools or schemas: generated whole, sent as one chunk
        delta = {"role": "assistant", "content": message.get("content")}
        if message.get("tool_calls"):
            delta["tool_calls"] = [{"index": i, **c} for i, c in enumerate(message["tool_calls"])]
        yield sse({**base, "object": "chat.completion.chunk",
                   "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
        yield from finish_events(base, n_prompt, message.get("content") or "", body, finish, n_out)
    return StreamingResponse(replay(), media_type="text/event-stream")


def finish_events(base, n_prompt, text, body, finish="stop", n_out=None):
    n_out = len(tok(text)["input_ids"]) if n_out is None else n_out
    chunk = {**base, "object": "chat.completion.chunk"}
    yield sse({**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    if (body.get("stream_options") or {}).get("include_usage"):
        yield sse({**chunk, "choices": [], "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_out,
                                                     "total_tokens": n_prompt + n_out}})
    yield sse("[DONE]")
```

The parts worth studying, because every OpenAI-compatible server must do the same:

- **`to_template`** converts the wire messages into what the model's chat template expects. Tool-call
  arguments travel as JSON *strings* on the wire but must be objects for the template, and message content
  can arrive as a list of parts rather than a string. Frameworks differ in which form they send.
- **Tools** go into the chat template, which renders them into the system prompt (Qwen lists them inside
  `<tools>` tags, as Chapter 4 showed). With `tool_choice="auto"` the model decides; the server then
  parses `<tool_call>` blocks out of the text and returns them as structured `tool_calls`.
- **`tool_choice="required"`** or a named tool cannot be left to the model's mood, so the server
  **constrains** decoding to a JSON schema of the allowed calls, after writing the `<tool_call>` tag itself.
  The same constrained decoding (Outlines, §4.5) implements `response_format` with a JSON schema. This is
  how hosted providers can promise valid structured output: the model cannot produce an invalid token.
- **`finish_reason` reports what stopped generation.** `"length"` means `max_tokens` ran out: no end
  token was generated, or, for a schema-constrained reply, the JSON is incomplete, which is the only way
  constrained output can be invalid. An earlier version of this server derived it by re-tokenizing the
  reply, and that undercounts constrained output: constrained decoding emits tokens such as `{ "answer" :`
  that the tokenizer would not choose for the same text, so a reply cut off at 150 tokens re-tokenized to
  fewer and was reported as `"stop"`. Clients rely on this field; the OpenAI SDK's `parse` raises
  `LengthFinishReasonError` on `"length"` instead of attempting to parse the truncated JSON. The `usage`
  block here still re-tokenizes, so it can undercount by a few tokens; a serving engine reports the
  tokens it generated.
- **One generation at a time.** A lock serializes requests: concurrency without batching would only make
  every request slower. Serving engines batch requests instead (§3.11).

Start it with `REQUEST_LOG=requests.jsonl uvicorn openai_local:app --port 8001`, then point any client at
`http://127.0.0.1:8001/v1`.

### The SDK in practice

The listing below uses the SDK the way a service should: a client created once with an explicit timeout
and retry count, the usage block read on every call, streaming with time to first token measured,
structured output parsed into a Pydantic model, one tool call executed by our code, and a connection
failure turned into a typed exception.

```python
"""openai_basics.py — the OpenAI SDK on any OpenAI-compatible server: text, streams, schemas, tools."""
import json
import os
import time

import openai
from openai import OpenAI
from pydantic import BaseModel, Field

BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8001/v1")    # unset it to use api.openai.com
MODEL = os.environ.get("MODEL", "qwen2.5-0.5b-instruct")
client = OpenAI(base_url=BASE_URL, api_key=os.environ.get("OPENAI_API_KEY", "local"),
                timeout=30.0, max_retries=2)            # retries 408/409/429/5xx and connection errors

# 1. A plain completion. The usage block is what you are billed for.
completion = client.chat.completions.create(
    model=MODEL, max_tokens=60,
    messages=[{"role": "system", "content": "You are a concise assistant."},
              {"role": "user", "content": "In one sentence, what is a vector database?"}])
print("1.", completion.choices[0].message.content)
print("   finish_reason:", completion.choices[0].finish_reason, "| usage:", completion.usage.model_dump(
    include={"prompt_tokens", "completion_tokens"}))

# 2. Streaming: the first token arrives long before the last one.
start, first, pieces = time.perf_counter(), None, []
stream = client.chat.completions.create(
    model=MODEL, max_tokens=80, stream=True, stream_options={"include_usage": True},
    messages=[{"role": "user", "content": "Name three uses of embeddings, one line each."}])
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        first = first or time.perf_counter()
        pieces.append(chunk.choices[0].delta.content)
    if chunk.usage:                                     # the last chunk carries the usage
        tokens = chunk.usage.completion_tokens
total = time.perf_counter() - start
print(f"2. first token after {first - start:.2f} s, {tokens} tokens in {total:.2f} s; "
      f"text: {''.join(pieces)!r}")


# 3. Structured output: the SDK turns the Pydantic model into a JSON schema and parses the reply.
class Ticket(BaseModel):
    category: str = Field(description="One of: billing, shipping, technical, other")
    urgent: bool
    summary: str = Field(description="At most ten words")


parsed = client.chat.completions.parse(
    model=MODEL, response_format=Ticket,
    messages=[{"role": "system", "content": "Classify the support message."},
              {"role": "user",
               "content": "My card was charged twice for order A-1042, please fix it today!"}])
print("3.", repr(parsed.choices[0].message.parsed))


# 4. One tool call, run by our code, with the result sent back.
class GetOrderStatus(BaseModel):
    """Look up the shipping status of an order by its ID."""
    order_id: str = Field(description="Order ID, for example A-1042")


ORDERS = {"A-1042": {"status": "shipped", "carrier": "DHL", "expected_delivery": "2026-12-09"}}
messages = [{"role": "system", "content": "You are the support assistant of an online shop."},
            {"role": "user", "content": "Where is my order A-1042?"}]
tools = [openai.pydantic_function_tool(GetOrderStatus)]
for choice in ("auto", "required"):                     # the model decides, or must call a tool
    reply = client.chat.completions.create(model=MODEL, messages=messages, tools=tools, tool_choice=choice)
    message = reply.choices[0].message
    print(f"4. tool_choice={choice}: finish_reason {reply.choices[0].finish_reason}, "
          f"{len(message.tool_calls or [])} tool call(s), text {(message.content or '')[:60]!r}")
if message.tool_calls:
    messages.append(message.model_dump(exclude_none=True))         # the assistant turn with its calls
    for call in message.tool_calls:
        args = GetOrderStatus.model_validate_json(call.function.arguments)  # validate before running
        result = ORDERS.get(args.order_id, {"error": "no such order"})
        print(f"   {call.function.name}({args.order_id!r}) -> {result}")
        messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
    final = client.chat.completions.create(model=MODEL, messages=messages, max_tokens=60)
    print("   answer:", final.choices[0].message.content)

# 5. Errors: a connection failure is retried, then raised as a typed exception.
broken = OpenAI(base_url="http://127.0.0.1:9/v1", api_key="local", timeout=2.0, max_retries=2)
start = time.perf_counter()
try:
    broken.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "hi"}])
except openai.APIConnectionError as e:
    print(f"5. {type(e).__name__} after {time.perf_counter() - start:.1f} s (3 attempts with backoff)")
```

Output from our run:

```text
1. A vector database is a type of database that stores and organizes data using vectors, which are mathematical representations of points in space.
   finish_reason: stop | usage: {'completion_tokens': 26, 'prompt_tokens': 29}
2. first token after 0.49 s, 80 tokens in 11.33 s; text: '1. **Sentiment Analysis**: Embeddings can be used to analyze the sentiment of text, allowing for the identification of positive, negative, or neutral sentiments in a document or review. This is particularly useful in natural language processing and sentiment analysis tasks.\n\n2. **Text Classification**: Embeddings can be used to classify text into predefined categories or classes. For example, in the field of information retrieval,'
3. Ticket(category='charge twice', urgent=True, summary='我的卡被两次充值了，麻烦您今天处理一下。')
4. tool_choice=auto: finish_reason stop, 0 tool call(s), text "To help you find the status of your order A-1042, I'll need "
4. tool_choice=required: finish_reason tool_calls, 1 tool call(s), text ''
   GetOrderStatus('A-1042') -> {'status': 'shipped', 'carrier': 'DHL', 'expected_delivery': '2026-12-09'}
   answer: Your order A-1042 has been shipped and is expected to arrive by December 9, 2026.
5. APITimeoutError after 7.4 s (3 attempts with backoff)
```

- **You pay for tokens you did not write.** The first request's two short messages came to 29 prompt
  tokens because the chat template adds role markers and separators around every message. They are small
  here and add up in long conversations, and the usage block, not your own count of the text, is what the
  bill is based on.
- **The first token is the latency users feel.** It arrived after 0.49 s; the 80 tokens took 11.33 s,
  about  0.14 s per token on this laptop's CPU. The text then stops mid-sentence ("in the field of
  information retrieval,") because `max_tokens=80` ran out. The stream's final chunk carries the
  `finish_reason`; check it, and show an answer that ran out of tokens as cut off rather than as complete
  (§11.13).
- **A schema guarantees the shape of the answer, not its sense.** The reply parsed into a valid `Ticket`,
  yet its category is "charge twice", not one of the four the field's description lists, and the summary
  is a sentence in Chinese rather than ten English words. A description is a hint to the model; the schema
  only says `str`. Declare the category as `Literal["billing", "shipping", "technical", "other"]` and
  constrained decoding cannot produce anything else; constraints that a schema cannot express, such as
  length or language, need validation after parsing and a retry or a rejection (§4.5). Small models
  trained on much Chinese text, Qwen among them, drift into it like this.
- **`tool_choice` decides who decides.** With `"auto"` the model asked for more information in text
  instead of calling the tool; with `"required"` it produced a valid call for A-1042, our code ran it, and
  the final answer used the result correctly. Forcing a call is legitimate when your code already knows a
  tool is needed. Why `"auto"` failed here is the subject of the next experiment.
- **7.4 seconds to learn that nothing is listening.** The SDK made three attempts with a 2-second timeout
  each and waited between them with jittered exponential backoff (0.5 s, then 1 s, each reduced by up to
  25%): 3 × 2 + about 1.4 = 7.4 s. On Windows, where we ran this, a connection to a closed local port is
  retried for about two seconds instead of being refused at once, so each attempt ran into the timeout and
  the error is `APITimeoutError`; where the port refuses at once, as on Linux, the same code would fail
  with a connection error after only the 1 to 1.5 s of backoff. Both are subclasses of
  `APIConnectionError`, which is the class to catch.

### Tool descriptions are prompts

Step 4 of that listing asked about order A-1042, and the tool's own description gave A-1042 as its
example. With `tool_choice="auto"`, the model answered in text instead of calling the tool. Was the
collision between the example and the real ID the cause? A small experiment answers it: the same
question about three order IDs, against three versions of the description, with greedy decoding.

```python
"""tool_probe.py — a tool description is a prompt: does the example ID in it change whether the model calls
the tool? Three order IDs asked about, three descriptions (two examples and none), tool_choice "auto"."""
import json
import os

from openai import OpenAI

client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8001/v1"),
                api_key=os.environ.get("OPENAI_API_KEY", "local"), timeout=120)
MODEL = os.environ.get("MODEL", "qwen2.5-0.5b-instruct")
SYSTEM = "You are the support assistant of an online shop. Use tools for order data; never guess it."


def order_tool(example: str | None) -> dict:
    hint = f"Order ID, for example {example}" if example else "Order ID"
    return {"type": "function", "function": {
        "name": "get_order_status", "description": "Look up the shipping status of an order by its ID.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string", "description": hint}},
                       "required": ["order_id"]}}}


EXAMPLES = ["A-1042", "B-7731", None]
print(f"{'asked about':<13}" + "".join(f"{'example ' + (e or 'none'):<18}" for e in EXAMPLES))
for asked in ("A-1042", "A-2001", "B-7731"):
    cells = []
    for example in EXAMPLES:
        reply = client.chat.completions.create(
            model=MODEL, tools=[order_tool(example)], max_tokens=80,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": f"Where is my order {asked}?"}])
        calls = reply.choices[0].message.tool_calls or []
        args = json.loads(calls[0].function.arguments) if calls else {}
        cells.append(f"called ({args.get('order_id')})" if calls else "no call")
    print(f"{asked:<13}" + "".join(f"{c:<18}" for c in cells))
```

Output from our run:

```text
asked about  example A-1042    example B-7731    example none
A-1042       no call           called (A-1042)   no call
A-2001       called (A-2001)   called (A-2001)   no call
B-7731       called (B-7731)   no call           no call
```

- **The collision explains step 4.** Whenever the order asked about was the description's own example, the
  model answered without calling the tool: A-1042 with the A-1042 example, and B-7731 with the B-7731
  example. Whenever they differed, it called the tool with the right ID, in all four cases.
- **An example still helps.** With no example in the description, the model called the tool for none of
  the three orders. For this model, the example is what tells it that a string such as "A-2001" is an
  order ID it can pass on.
- **Nine requests are an observation, not a law.** Greedy decoding makes each cell repeatable, not
  representative, and a larger model may behave differently. The lesson that does generalize is that a
  tool's name, description and parameter descriptions are part of the prompt, and small edits to them
  change behavior.
- **What to do about it.** Use example values that cannot be real, or describe the format instead ("a
  letter, a hyphen and four digits"). Keep a small evaluation set of questions with the tool call each one
  should produce, and run it whenever a description, a model or a prompt changes, as Chapter 9 does for
  tool selection (§9.14). The rest of this chapter's examples use B-7731, which is not an order in the
  demo data.

### What the SDK does for you

- **Retries with backoff.** By default the client retries twice on connection errors, timeouts, 408,
  409, 429 and 5xx responses, with exponential backoff (0.5 s doubling to at most 8 s). It honors the
  `retry-after` header that comes with a 429, and does not retry at all when that header asks for more
  than two minutes. Do not wrap calls in a second retry loop (§11.12): the attempts multiply.
- **Timeouts.** The default timeout is generous (ten minutes). Set one that matches your latency budget,
  per client or per request with `client.with_options(timeout=...)`.
- **Typed responses and errors.** Responses are Pydantic models; errors are a hierarchy
  (`APIConnectionError`, `APITimeoutError`, `RateLimitError`, `BadRequestError`, `APIStatusError`, ...)
  that lets you handle each class differently.
- **Structured output.** `chat.completions.parse(response_format=Model)` sends a strict JSON schema
  derived from the model and returns `message.parsed`, already validated; `responses.parse(text_format=
  Model)` does the same in the Responses API.
- **Async.** `AsyncOpenAI` has the same interface with `await`, for FastAPI services (§11.3).

### The Responses API

On OpenAI's own platform, the Responses API replaces the list of messages with **instructions** plus
**input items**, returns a list of **output items** (messages, function calls, reasoning items), and can
keep the conversation on the server so that a follow-up sends only the new turn with
`previous_response_id`. The listing below covers the three patterns you will use most. It was tested
against a mock transport that checks each request and replays documented response shapes; with an API
key it runs unchanged.

```python
"""openai_responses.py — the Responses API: instructions and input, typed output, tools, server state."""
import json
import os

from openai import OpenAI
from pydantic import BaseModel

MODEL = os.environ.get("OPENAI_MODEL", "gpt-6.2-sol")


class Ticket(BaseModel):
    category: str
    urgent: bool
    summary: str


def classify(client: OpenAI, text: str) -> Ticket:
    response = client.responses.parse(model=MODEL, instructions="Classify the support message.",
                                      input=text, text_format=Ticket)
    return response.output_parsed                       # a Ticket, validated by the SDK


def follow_up(client: OpenAI, first: str, second: str) -> tuple[str, str]:
    """With store=True (the default) the server keeps the conversation; send only the new turn."""
    r1 = client.responses.create(model=MODEL, input=first)
    r2 = client.responses.create(model=MODEL, input=second, previous_response_id=r1.id)
    return r1.output_text, r2.output_text


def order_status(client: OpenAI, question: str, lookup) -> str:
    tools = [{"type": "function", "name": "get_order_status", "description": "Shipping status of an order.",
              "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                             "required": ["order_id"], "additionalProperties": False}, "strict": True}]
    items: list = [{"role": "user", "content": question}]
    response = client.responses.create(model=MODEL, input=items, tools=tools)
    calls = [item for item in response.output if item.type == "function_call"]
    if not calls:
        return response.output_text
    items += response.output                            # the call items (and any reasoning) stay in context
    for call in calls:
        result = lookup(**json.loads(call.arguments))
        items.append({"type": "function_call_output", "call_id": call.call_id, "output": json.dumps(result)})
    return client.responses.create(model=MODEL, input=items, tools=tools).output_text


if __name__ == "__main__":
    client = OpenAI()                                   # reads OPENAI_API_KEY
    print(classify(client, "My card was charged twice for order A-1042, please fix it today!"))
    print(follow_up(client, "My name is Ada.", "What is my name?"))
    print(order_status(client, "Where is order A-1042?", lambda order_id: {"status": "shipped"}))
```

Three differences from Chat Completions matter in practice. Tool calls are output items with a `call_id`,
and results go back as `function_call_output` items rather than `tool` messages, as Chapter 4's
`tool_loop.py` showed. With `store=True`, the default, OpenAI keeps the conversation for you; that saves
bandwidth and lets reasoning items carry over between turns, but it puts conversation data on the
provider's side, which your data-retention policy must allow. And the response's `output_text` property
joins all text output, which is convenient but hides any non-text items; check `output` when tools or
reasoning are involved.

> [!WARNING]
> **Common mistakes**
> - **No timeout, or a retry loop around the SDK's own retries.** The first hangs workers for minutes;
>   the second turns a rate limit into a storm.
> - **Ignoring `finish_reason`.** `"length"` means the answer was cut off by `max_tokens`; `"tool_calls"`
>   means the model wants a tool, not that it answered. Check it before using the content.
> - **Trusting tool arguments.** Validate them against the tool's schema before running anything, as the
>   listing does with `model_validate_json`.
> - **Hard-coding the model name and base URL.** Read them from configuration, so that switching to a
>   local server, another region or another provider is a deployment change, not a code change.

> **Key takeaways**
> - You pay for tokens you did not write: two short messages came to 29 prompt tokens once the chat
>   template added its markers. Bill from the `usage` block, not from your own count.
> - A JSON schema guarantees the **shape** of an answer, not its sense. Use `Literal[...]` types for
>   categories, and validate rules a schema cannot express, such as length or language.
> - Tool descriptions are prompts: when the order asked about matched the description's example ID, the
>   model answered without calling the tool. Use example values that cannot be real.
> - `tool_choice="auto"` lets the model decide; `"required"` forces a call when your code already knows
>   one is needed.
> - Default retries are slow against a dead endpoint: three attempts with a 2-second timeout took 7.4 s.
>   Catch `APIConnectionError`, and own retries in one place.

---

## 7.3 The Anthropic SDK

> **In plain words.** Anthropic's Messages API has a different shape from OpenAI's: the system prompt is a
> separate parameter, the output length must always be set, and both requests and responses are lists of
> typed blocks (text, images, documents, tool calls, tool results, thinking). Current Claude models choose
> their own sampling settings, so you steer them with the prompt, an effort setting and structured output
> instead.

### The Messages API in five rules

Anthropic's Python SDK (`anthropic`) wraps the Messages API, whose shape differs from Chat Completions in
ways that matter when you write or translate code:

1. **The system prompt is a separate parameter**, not a message. It can be a string or a list of text
   blocks, which is how parts of it are marked for caching.
2. **`max_tokens` is required.** There is no default output length.
3. **Content is a list of typed blocks**, in requests and responses: `text`, `image`, `document`,
   `tool_use`, `tool_result`, `thinking`, and others. A response is not "a string"; read the blocks you
   need by type.
4. **Tool results go back in a `user` message** as `tool_result` blocks that name the `tool_use_id`, all
   results of one turn in one message (§4.6).
5. **Current models choose their own sampling.** `temperature`, `top_p` and `top_k` are rejected by
   current Claude models; you steer them with the prompt, with `output_config={"effort": ...}` (how much
   the model thinks before answering, from `low` to `max`) and with structured output. Claude Opus 5.5
   always uses adaptive thinking: it decides per request how much to reason.

Which model to call is a cost decision as much as a quality one. At the time of writing, Anthropic lists
Claude Opus 5.5 at \$4 per million input tokens and \$20 per million output tokens, Claude Sonnet 5.5 at
\$2 and \$10, and Claude Haiku 5.5 at \$0.10 and \$0.50 for prompts up to 100,000 tokens (five times that
above). Keep the model name in configuration and check the pricing page before you plan a budget.

### The SDK in practice

The listing covers the calls a service needs: a plain message with an effort setting, streaming, typed
output, prompt caching for a document that every request shares, and the SDK's tool runner. It was tested
offline against a mock transport that checks each request and replays the documented response shapes,
including the server-sent events of a stream; with an API key (or a session from `ant auth login`) it runs
unchanged.

```python
"""anthropic_basics.py — the Anthropic SDK: messages, streaming, typed output, caching, the tool runner."""
import json
import os

import anthropic
from anthropic import beta_tool
from pydantic import BaseModel, Field

MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-opus-5-5")


def text_of(message) -> str:
    """A reply is a list of content blocks (text, thinking, tool_use, ...); keep the text."""
    return "".join(block.text for block in message.content if block.type == "text")


def ask(client: anthropic.Anthropic, question: str) -> tuple[str, dict]:
    message = client.messages.create(
        model=MODEL, max_tokens=1024,
        system="You are a concise assistant.",
        output_config={"effort": "low"},                # a simple question needs little thinking
        messages=[{"role": "user", "content": question}])
    return text_of(message), {"in": message.usage.input_tokens, "out": message.usage.output_tokens,
                              "stop": message.stop_reason}


def stream_answer(client: anthropic.Anthropic, question: str, on_text=print) -> int:
    with client.messages.stream(model=MODEL, max_tokens=4096,
                                messages=[{"role": "user", "content": question}]) as stream:
        for text in stream.text_stream:                 # text deltas as they arrive
            on_text(text)
        final = stream.get_final_message()              # the whole message, as create() would return it
    return final.usage.output_tokens


class Ticket(BaseModel):
    category: str = Field(description="One of: billing, shipping, technical, other")
    urgent: bool
    summary: str = Field(description="At most ten words")


def classify(client: anthropic.Anthropic, text: str) -> Ticket:
    response = client.messages.parse(
        model=MODEL, max_tokens=1024, output_format=Ticket,        # constrained to the model's JSON schema
        system="Classify the support message.",
        messages=[{"role": "user", "content": text}])
    return response.parsed_output


def ask_about(client: anthropic.Anthropic, manual: str, question: str) -> tuple[str, int, int]:
    """The manual is the same for every question: mark it cacheable and pay full price once."""
    message = client.messages.create(
        model=MODEL, max_tokens=1024,
        system=[{"type": "text", "text": "Answer from the product manual below."},
                {"type": "text", "text": manual, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": question}])
    usage = message.usage
    return text_of(message), usage.cache_creation_input_tokens, usage.cache_read_input_tokens


ORDERS = {"A-1042": {"status": "shipped", "carrier": "DHL", "expected_delivery": "2026-12-09"}}


@beta_tool
def get_order_status(order_id: str) -> str:
    """Look up the shipping status of an order by its ID.

    Args:
        order_id: Order ID, for example B-7731 (a format example, not a real order).
    """
    return json.dumps(ORDERS.get(order_id, {"error": f"no order with id {order_id}"}))


def support_answer(client: anthropic.Anthropic, question: str) -> str:
    """The tool runner (beta) runs the loop of §4.6: call, execute, send results, repeat until done."""
    runner = client.beta.messages.tool_runner(
        model=MODEL, max_tokens=4096, tools=[get_order_status],
        system="You are the support assistant of an online shop. Use tools for order data; never guess it.",
        messages=[{"role": "user", "content": question}])
    for message in runner:                              # one message per model turn
        last = message
    return text_of(last)


if __name__ == "__main__":
    client = anthropic.Anthropic()                      # ANTHROPIC_API_KEY, or an `ant auth login` session
    try:
        print(ask(client, "In one sentence, what is a vector database?"))
        print(classify(client, "My card was charged twice for order A-1042, please fix it today!"))
        print(support_answer(client, "Where is my order A-1042?"))
    except anthropic.RateLimitError:                    # still rate limited after the SDK's retries
        print("Rate limited; try again later.")
    except anthropic.APIStatusError as e:
        print(f"API error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError:
        print("Network error.")
```

What each function shows:

- **`ask`** reads only text blocks: with adaptive thinking, a response can start with a `thinking` block,
  and code that takes `content[0].text` breaks the day thinking appears. `stop_reason` says why the
  model stopped: `end_turn`, `max_tokens` (cut off), `tool_use`, `refusal` and a few others; check it as
  you would check `finish_reason`.
- **`stream_answer`** uses the `messages.stream` helper, which yields text deltas and then assembles the
  final message. Prefer streaming for anything long: the SDK refuses a non-streaming request whose
  `max_tokens` could take longer than about ten minutes, because idle connections get dropped.
- **`classify`** passes a Pydantic model as `output_format`. The SDK sends its JSON schema as
  `output_config.format`, the API constrains decoding to it, and `parsed_output` is a validated `Ticket`.
- **`ask_about`** marks the manual as cacheable. The first request writes the cache (billed at 1.25 times
  the input price for the default five-minute lifetime); requests within the lifetime that share the same
  prefix read it at a tenth of the price. The usage block reports both counts: if
  `cache_read_input_tokens` stays at zero, something in the prefix changes between requests (§11.6).
- **`support_answer`** uses the tool runner: `@beta_tool` turns a typed, documented function into a tool
  definition, and the runner executes the loop of §4.6 until the model stops calling tools.

The offline test recorded what the runner sends. The tool definition comes from the function's signature
and docstring:

```text
{"name": "get_order_status", "description": "Look up the shipping status of an order by its ID.",
 "input_schema": {"additionalProperties": false, "properties": {"order_id": {"description": "Order ID,
 for example B-7731 (a format example, not a real order).", "title": "Order Id", "type": "string"}},
 "required": ["order_id"], "type": "object"}}
```

and the two requests of the conversation carried `"thread": {"type": "create"}` and
`"thread": {"type": "continue", "previous_message_id": "msg_1"}`. In current SDK versions the tool runner
keeps the conversation in a **message thread** (a beta feature) on the server for a few minutes, so each
continuation sends only the new `tool_result` message, without the system prompt, the tools or the
history; the SDK replays the full conversation if the thread has expired. That makes long tool loops
smaller and faster to send, but it means the system prompt and tools cannot change mid-run; pass
`thread=False` when creating the runner if you need that.

### Errors, retries and limits

The SDK's defaults match the OpenAI SDK's: two retries with exponential backoff on connection errors,
408, 409, 429 and 5xx responses, and a ten-minute timeout. Override them per client
(`anthropic.Anthropic(timeout=20.0, max_retries=3)`) or per call (`client.with_options(...)`). Errors are
typed (`RateLimitError`, `BadRequestError`, `APIStatusError`, `APIConnectionError`, ...), and every
response carries a `_request_id` to log for support cases. For work that can wait, the Message Batches API
processes requests asynchronously at half price (§11.17).

Two behaviors of current models trip up code written for older ones. Forcing a tool with
`tool_choice={"type": "any"}` or a named tool returns a 400 on Claude Opus 5.5 and Sonnet 5.5: leave
`tool_choice` on `auto`, ask for the tool in the prompt, use `"strict": True` to guarantee valid
arguments, and check whether a call came back. And assistant **prefill** (ending the conversation with
a partial assistant message to steer the format) is no longer supported; use structured output instead.

> [!WARNING]
> **Common mistakes**
> - **Reading `response.content[0].text`.** The first block may be thinking or a tool call. Filter by
>   `block.type`.
> - **Dropping blocks when continuing a tool loop.** Append the whole `response.content` as the
>   assistant turn: thinking blocks carry signatures that must come back unchanged.
> - **Sending `temperature` out of habit.** Current models reject it; frameworks that send it by default
>   need it removed from their configuration.
> - **Caching a prefix that changes.** A timestamp, a request ID or an unsorted JSON dump early in the
>   system prompt invalidates the cache on every request. Put stable content first.

> **Key takeaways**
> - Five rules: separate `system` parameter; `max_tokens` is required; content is a list of typed blocks;
>   tool results go back in a `user` message that names the `tool_use_id`; `temperature`, `top_p` and
>   `top_k` are rejected by current models.
> - Model choice is a cost decision: at the time of writing, Opus 5.5 is \$4/\$20, Sonnet 5.5 \$2/\$10 and
>   Haiku 5.5 \$0.10/\$0.50 per million input/output tokens. Keep the model name in configuration.
> - Two cost levers come built in: prompt caching (stable content first; `cache_read_input_tokens` of zero
>   means the prefix changes between requests) and the Message Batches API for work that can wait.
> - Handle `RateLimitError`, `APIStatusError` and `APIConnectionError`, and remember the SDK already
>   retries twice by default.

---

## 7.4 A Thin Provider-Agnostic Layer

> **In plain words.** As soon as an application uses a second model provider, for a fallback, a cheaper
> model or a local model in development, provider-specific code starts to spread. A thin layer of your own
> stops it: your application speaks one neutral message format, and one small adapter per provider
> translates it. Fallbacks, routing, budgets and logging then work the same way for every model.

Chapter 4's `tool_loop.py` implemented the same tool loop twice, once per wire format, around one tool
registry. As soon as an application uses a second provider, for a fallback, a cheaper model for easy
requests, or a local model in development, that duplication spreads through the codebase unless you put
a layer in between. The layer does not need to be large. It needs four things:

- **A neutral message format** that your application code builds: user and assistant turns, tool calls
  and tool results, with no provider fields.
- **One adapter per wire format**, which translates neutral messages into a request and the response
  back into a neutral reply with text, tool calls and token counts.
- **A tool registry** that both adapters render into their own tool definitions.
- **Policies on top of the interface**: fallback, routing, budgets, logging. They compose because every
  model looks the same to them.

```mermaid
flowchart TB
    subgraph APP["Application code"]
        direction LR
        A["agent(model, system,<br/>question, tools)"] ~~~ T["Tool registry<br/>(Pydantic args + function)"]
    end
    subgraph POL["Policies (any ChatModel)"]
        direction LR
        F["Fallback"] ~~~ R["Router, budget,<br/>logging (yours)"]
    end
    subgraph ADP["Adapters, one per format"]
        direction LR
        O["OpenAIChat<br/>Chat Completions"] ~~~ N["AnthropicChat<br/>Messages"]
    end
    subgraph SRV["Model servers"]
        direction LR
        S1["OpenAI, Azure,<br/>vLLM, Ollama, local"] ~~~ S2["Anthropic API,<br/>Bedrock, Vertex"]
    end
    APP --> POL
    POL --> ADP
    ADP --> SRV
```

*Figure 7.2 — A provider-agnostic layer: application code depends on one interface; adapters own the wire
formats; policies wrap any model.*

The application at the top never sees a provider's types. Policies such as a fallback take models and
return a model, so they stack: a router can choose between two fallback chains. The adapters are the only
code that knows a wire format, and each is about thirty lines.

```python
"""providers.py — a thin provider-agnostic layer: one message format, a tool registry, two wire formats."""
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from pydantic import BaseModel, ValidationError


@dataclass
class Tool:
    name: str
    description: str
    args: type[BaseModel]
    fn: Callable[[BaseModel], Any]

    def schema(self) -> dict:
        return {**self.args.model_json_schema(), "additionalProperties": False}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class Reply:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    raw: Any = None                                     # provider-specific content to send back unchanged


# The neutral conversation: {"role": "user" | "assistant", "content": str, "tool_calls": [...]}
# and {"role": "tool", "id": ..., "content": str, "is_error": bool}. Adapters translate it.
class ChatModel(Protocol):
    name: str

    def complete(self, system: str, messages: list[dict], tools: list[Tool] = ()) -> Reply: ...


class OpenAIChat:
    """Chat Completions wire format: OpenAI, Azure OpenAI, vLLM, Ollama, llama.cpp, LiteLLM, ..."""

    def __init__(self, client, model: str):
        self.client, self.model, self.name = client, model, f"openai:{model}"

    def complete(self, system, messages, tools=()):
        wire = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "tool":
                wire.append({"role": "tool", "tool_call_id": m["id"], "content": m["content"]})
            elif m.get("tool_calls"):
                wire.append({"role": "assistant", "content": m["content"] or None, "tool_calls": [
                    {"id": c.id, "type": "function",
                     "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                    for c in m["tool_calls"]]})
            else:
                wire.append({"role": m["role"], "content": m["content"]})
        kwargs = {"tools": [{"type": "function",
                             "function": {"name": t.name, "description": t.description,
                                          "parameters": t.schema()}} for t in tools]} if tools else {}
        start = time.perf_counter()
        r = self.client.chat.completions.create(model=self.model, messages=wire, max_tokens=1024, **kwargs)
        msg = r.choices[0].message
        calls = [ToolCall(c.id, c.function.name, json.loads(c.function.arguments or "{}"))
                 for c in msg.tool_calls or []]
        return Reply(msg.content or "", calls, r.usage.prompt_tokens, r.usage.completion_tokens,
                     time.perf_counter() - start)


class AnthropicChat:
    """Messages wire format: system apart, tool calls and results as content blocks."""

    def __init__(self, client, model: str):
        self.client, self.model, self.name = client, model, f"anthropic:{model}"

    def complete(self, system, messages, tools=()):
        wire = []
        for m in messages:
            if m["role"] == "tool":                     # results go back in a user turn, merged if adjacent
                block = {"type": "tool_result", "tool_use_id": m["id"], "content": m["content"],
                         "is_error": m.get("is_error", False)}
                if wire and wire[-1]["role"] == "user" and isinstance(wire[-1]["content"], list):
                    wire[-1]["content"].append(block)
                else:
                    wire.append({"role": "user", "content": [block]})
            elif m.get("tool_calls"):                   # our blocks (thinking, tool_use) go back unchanged
                wire.append({"role": "assistant", "content": m.get("raw") or (
                    [{"type": "text", "text": m["content"]}] if m["content"] else []) + [
                    {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                    for c in m["tool_calls"]]})
            else:
                wire.append({"role": m["role"], "content": m["content"]})
        kwargs = {"tools": [{"name": t.name, "description": t.description, "input_schema": t.schema()}
                            for t in tools]} if tools else {}
        start = time.perf_counter()
        r = self.client.messages.create(model=self.model, max_tokens=4096, system=system, messages=wire,
                                        **kwargs)
        text = "".join(b.text for b in r.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, b.input) for b in r.content if b.type == "tool_use"]
        return Reply(text, calls, r.usage.input_tokens, r.usage.output_tokens, time.perf_counter() - start,
                     raw=r.content)                     # thinking blocks must go back with their signatures


def run_tool(tools: dict[str, Tool], call: ToolCall) -> tuple[str, bool]:
    """Validate, run, and turn every failure into a result the model can read (§4.6)."""
    tool = tools.get(call.name)
    if tool is None:
        return json.dumps({"error": f"unknown tool {call.name}"}), True
    try:
        return json.dumps(tool.fn(tool.args.model_validate(call.arguments))), False
    except ValidationError as e:
        return json.dumps({"error": "invalid arguments", "details": e.errors(include_url=False)}), True
    except Exception as e:
        return json.dumps({"error": f"{type(e).__name__}: tool failed"}), True


def agent(model: ChatModel, system: str, question: str, tools: list[Tool],
          max_steps: int = 5) -> tuple[str, list]:
    """One loop for every provider. Returns the answer and a trace of (step, model, tokens, s, calls)."""
    registry, messages, trace = {t.name: t for t in tools}, [{"role": "user", "content": question}], []
    for step in range(max_steps):
        reply = model.complete(system, messages, tools)
        trace.append((step, model.name, reply.input_tokens, reply.output_tokens, round(reply.seconds, 2),
                      [f"{c.name}({c.arguments})" for c in reply.tool_calls]))
        if not reply.tool_calls:
            return reply.text, trace
        messages.append({"role": "assistant", "content": reply.text, "tool_calls": reply.tool_calls,
                         "raw": reply.raw})
        for call in reply.tool_calls:
            result, is_error = run_tool(registry, call)
            messages.append({"role": "tool", "id": call.id, "content": result, "is_error": is_error})
    raise RuntimeError(f"no answer after {max_steps} steps")


class Fallback:
    """Try models in order; move on only for errors that another provider might not have."""

    def __init__(self, *models: ChatModel, retryable: tuple[type[Exception], ...]):
        self.models, self.retryable = models, retryable
        self.name = " > ".join(m.name for m in models)

    def complete(self, system, messages, tools=()):
        for model in self.models[:-1]:
            try:
                return model.complete(system, messages, tools)
            except self.retryable:                      # outage, rate limit, timeout: try the next one
                continue
        return self.models[-1].complete(system, messages, tools)
```

Notes on the design:

- **`Reply` normalizes usage.** Input and output tokens are named differently by every provider
  (`prompt_tokens` against `input_tokens`); normalizing them here is what makes per-request cost
  logging (§11.17) one line of code.
- **`raw` keeps what must go back unchanged.** Anthropic requires the assistant's blocks, thinking
  signatures included, to come back verbatim in the next request. The neutral message carries them
  through without the application knowing; when a conversation moves between providers, the adapter
  rebuilds the blocks from the neutral tool calls instead.
- **`run_tool` never raises.** Unknown tools, invalid arguments and failing tools become results the model
  can read and react to, as in §4.6.
- **`Fallback` retries only errors that another provider might not have**: outages, rate limits,
  timeouts. A 400 for an invalid request would fail everywhere, so it propagates immediately.

The demo runs the loop against the local server, then behind a fallback whose first model points at a
port where nothing listens:

```python
"""providers_demo.py — the provider layer on the local server, then in a fallback whose primary is down."""
import os

import openai
from openai import OpenAI
from pydantic import BaseModel, Field

from providers import Fallback, OpenAIChat, Tool, agent

ORDERS = {"A-1042": {"status": "shipped", "carrier": "DHL", "expected_delivery": "2026-12-09"}}
SYSTEM = "You are the support assistant of an online shop. Use tools for order data; never guess it."


class OrderId(BaseModel):
    order_id: str = Field(description="Order ID, for example B-7731")   # not a real order (§7.2)


tools = [Tool("get_order_status", "Look up the shipping status of an order by its ID.", OrderId,
              lambda a: ORDERS.get(a.order_id, {"error": f"no order with id {a.order_id}"}))]
MODEL = os.environ.get("MODEL", "qwen2.5-0.5b-instruct")
local = OpenAIChat(OpenAI(base_url=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8001/v1"),
                          api_key="local", timeout=60), MODEL)
down = OpenAIChat(OpenAI(base_url="http://127.0.0.1:9/v1", api_key="local", timeout=2, max_retries=0),
                  "primary")

for model in (local, Fallback(down, local, retryable=(openai.APIConnectionError, openai.RateLimitError,
                                                       openai.InternalServerError))):
    answer, trace = agent(model, SYSTEM, "Where is my order A-1042?", tools)
    print(f"{model.name}\n  answer: {answer}")
    for step in trace:
        print(f"  step {step[0]}: {step[1]}, {step[2]} in / {step[3]} out tokens, {step[4]} s, "
              f"calls {step[5]}")
```

Output from our run:

```text
openai:qwen2.5-0.5b-instruct
  answer: Your order A-1042 has been shipped. It is expected to arrive by December 9, 2026.
  step 0: openai:qwen2.5-0.5b-instruct, 220 in / 55 out tokens, 4.58 s, calls ["get_order_status({'order_id': 'A-1042'})"]
  step 1: openai:qwen2.5-0.5b-instruct, 294 in / 28 out tokens, 5.16 s, calls []
openai:primary > openai:qwen2.5-0.5b-instruct
  answer: Your order A-1042 has been shipped. It is expected to arrive by December 9, 2026.
  step 0: openai:primary > openai:qwen2.5-0.5b-instruct, 220 in / 54 out tokens, 4.53 s, calls ["get_order_status({'order_id': 'A-1042'})"]
  step 1: openai:primary > openai:qwen2.5-0.5b-instruct, 294 in / 28 out tokens, 5.66 s, calls []
```

- **Two calls, one answer.** The model first asked for `get_order_status` with the right ID, then answered
  from the tool's result. The second call's input grew from 220 to 294 tokens because it carries the first
  call's tool request and result: every step of an agent sends the whole conversation again, which is why
  agent costs grow faster than their number of steps (§11.17). With an example ID that cannot collide with
  a real one, the small model called the tool on its own (compare §7.2's probe).
- **The fallback changed nothing in the application.** The same `agent` function ran unchanged behind
  `Fallback`. The trace names the chain, `openai:primary > openai:qwen2.5-0.5b-instruct`, but not which
  link answered; to see that the fallback served the request, log the model that the response reports, as
  §7.5 does with `response.model`.
- **The step times hide what the fallback cost.** Each step's seconds are measured inside the model that
  answered, so the attempts on the dead primary, each allowed up to its 2-second timeout, appear nowhere
  in the trace, and the two runs look equally fast. Measure latency around the whole request, count the
  failed attempts per route, and let a circuit breaker skip a primary that is known to be down instead of
  paying its timeout on every step (§11.12).

The Anthropic adapter was tested against a mock Messages API: two tool calls in one turn, one with an
invalid argument, the thinking block sent back with its signature, both results merged into one user
message, and the validation error returned to the model as a result.

### Where the thin layer stops

This layer handles text, tools and usage. It does not yet handle streaming, images and documents,
structured output, prompt caching hints or provider-specific features such as citations, each of which
needs a field in the neutral format and code in every adapter. Add them when you need them, and resist
the temptation to model every provider feature: a feature that only one provider has belongs in code that
knows it is talking to that provider. When the list of providers or features grows long, a maintained
library such as LiteLLM (§7.5) is cheaper than your own; when you need full control and few providers,
this layer is.

> [!TIP]
> Keep the layer in its own module with its own tests: a mock transport per adapter (as in this
> section), plus one live smoke test per provider in CI behind a flag. Provider APIs change; the tests
> tell you which adapter to update.

> **Key takeaways**
> - The layer needs four things: a **neutral message format**, **one adapter per wire format**, a **tool
>   registry** that each adapter renders its own way, and **policies** (fallback, routing, budgets,
>   logging) on top.
> - Every agent step resends the whole conversation: the second call's input grew from 220 to 294 tokens,
>   which is why agent costs grow faster than their number of steps.
> - A fallback can hide its own cost: time spent on the dead primary appeared nowhere in the per-step
>   trace. Measure latency around the whole request and add a circuit breaker.
> - Log the model the response reports, not the one you asked for, to see which link of a fallback chain
>   answered.

---

## 7.5 LiteLLM

> **In plain words.** LiteLLM is a maintained, much larger version of the thin layer: one `completion()`
> call in OpenAI's shape that it translates for more than a hundred providers, a router for retries, load
> balancing and fallbacks, a price table for cost tracking, and an optional proxy server that gives a
> whole organization one endpoint with keys and budgets.

LiteLLM is the maintained version of §7.4's idea at scale: one `completion()` function with the OpenAI
call shape, translated to more than a hundred providers, plus a `Router` for load balancing, retries and
fallbacks, cost tracking from a bundled price table, and an optional **proxy server** that puts all of it
behind one OpenAI-compatible endpoint with keys, budgets and logging for a whole organization. The
provider is part of the model string: `anthropic/claude-sonnet-5-5`, `openai/gpt-6.2-sol`,
`bedrock/...`, `vertex_ai/...`, or `openai/<name>` with an `api_base` for any OpenAI-compatible server.

```python
"""litellm_demo.py — one call shape for many providers, failover routing, cost from token counts."""
import os
import time

import litellm
from litellm import Router

LOCAL = {"model": "openai/qwen2.5-0.5b-instruct",    # "openai/" = any OpenAI-compatible server
         "api_base": os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8001/v1"), "api_key": "local"}
messages = [{"role": "user", "content": "In one sentence, what is a vector database?"}]

# 1. The provider is part of the model string: "anthropic/claude-sonnet-5-5", "openai/gpt-6.2-sol", ...
response = litellm.completion(messages=messages, max_tokens=60, **LOCAL)
usage = response.usage
print("1.", response.choices[0].message.content)
print(f"   {usage.prompt_tokens} prompt + {usage.completion_tokens} completion tokens")

# 2. What the same tokens would cost on hosted models, from LiteLLM's price table (check it against the
#    provider's pricing page: prices change).
for model in ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "gpt-6.2-sol"):
    cost_in, cost_out = litellm.cost_per_token(model=model, prompt_tokens=usage.prompt_tokens,
                                               completion_tokens=usage.completion_tokens)
    cost = cost_in + cost_out
    print(f"2. {model:<18} ${cost:.6f} per request, ${cost * 1e6:,.0f} per million")

# 3. A router: logical names map to deployments; a failing deployment falls back to the next one.
router = Router(model_list=[
    {"model_name": "chat", "litellm_params": {"model": "openai/primary", "api_base": "http://127.0.0.1:9/v1",
                                              "api_key": "local", "timeout": 2}},      # nothing listens here
    {"model_name": "chat-backup", "litellm_params": LOCAL},
], fallbacks=[{"chat": ["chat-backup"]}], num_retries=1)
start = time.perf_counter()
response = router.completion(model="chat", messages=messages, max_tokens=60)
print(f"3. answered by {response.model!r} after {time.perf_counter() - start:.1f} s:",
      response.choices[0].message.content)
```

Output from our run:

```text
1. A vector database is a type of database that stores and retrieves data using vector representations, which allow for efficient querying and indexing.
   39 prompt + 25 completion tokens
2. claude-haiku-5-5   $0.000016 per request, $16 per million
2. claude-sonnet-5-5  $0.000328 per request, $328 per million
2. claude-opus-5-5    $0.000656 per request, $656 per million
2. gpt-6.2-sol        $0.000328 per request, $328 per million
3. answered by 'Qwen/Qwen2.5-0.5B-Instruct' after 10.5 s: A vector database is a type of database that stores and retrieves data using vector representations, which allow for efficient querying and indexing.
```

- **The price table was right, the token counts were not theirs.** We checked the four rows against the
  providers' pricing pages on 7 December 2026, and they match. For example, Claude Haiku 5.5 at \$0.10 per
  million input tokens and \$0.50 per million output tokens gives 39 × 0.10 + 25 × 0.50 = 16.4 millionths
  of a dollar. But the 39 and 25 tokens were counted by Qwen's tokenizer. Claude and GPT models tokenize
  the same text differently, and even models of one family can differ: Anthropic documents that Haiku
  5.5's tokenizer produces about 30% more tokens than Haiku 4.5's for the same text. Use
  `cost_per_token` with the usage that each provider reports, never with counts from another model.
- **Prices in a package go stale.** LiteLLM ships its table with each release. Pin the version, compare
  the rows you depend on with the pricing pages when you upgrade, and override them for negotiated
  prices.
- **Most of the router's 10.5 seconds went to the dead deployment.** `num_retries=1` tried the primary
  twice before falling back. On Windows, where we ran this, a connection to a closed local port is
  retried for about two seconds instead of being refused at once, so each attempt ran into the 2-second
  timeout. Then came the backoff between attempts and the backup's own generation. The same mechanism
  turned §7.2's connection failure into an `APITimeoutError`, a subclass of `APIConnectionError`. In
  production a circuit breaker stops paying that price on every request once the primary is known to be
  down (§11.12).
- **`response.model` reports what answered.** The router was asked for `"chat"`; the response names the
  model the backup server actually ran. Log that field, not the name you requested: it is how you notice
  that traffic is being served by the fallback.

### When LiteLLM fits

- **Many providers or frequent switching.** Translating tools, streaming, images and errors for each
  provider is exactly the code you do not want to maintain.
- **A shared gateway.** The proxy gives every team one endpoint, one place for keys, per-team budgets
  and rate limits, and one log of every request and its cost; Project P7 builds such a gateway.
- **Cost tracking.** `completion_cost()` and `cost_per_token()` turn usage into dollars from the bundled
  price table, which you can override for negotiated prices or self-hosted models.

And when it does not: if you use one provider's advanced features (citations, server-side threads,
built-in tools), the translation either does not cover them or lags behind the provider's SDK, and the
OpenAI-shaped interface hides provider-specific response fields. Check the LiteLLM documentation for a
feature before you depend on it, and keep the provider SDK for the paths that need it.

> [!CAUTION]
> A gateway sees every prompt and every response of every team. Run it inside your network, restrict who
> can read its logs, and treat its configuration (all your provider keys) as a secret store (§11.15).

> **Key takeaways**
> - The provider is part of the model string (`anthropic/...`, `openai/...`), so switching providers is a
>   configuration change.
> - Its price table matched the providers' pages when checked, but only use it with each provider's own
>   token counts: tokenizers differ, even between versions of one model family.
> - Prices in a package go stale: pin the version and check the rows you depend on when you upgrade.
> - A router fallback took 10.5 s, mostly spent retrying a dead deployment. Log `response.model` to notice
>   when the fallback is serving traffic.

---

## 7.6 LangChain

> **In plain words.** LangChain is a large toolkit of interchangeable parts: prompt templates, chat-model
> wrappers for many providers, output parsers, tools, retrievers, and an agent builder with middleware.
> Everything is a *Runnable* with the same `invoke`, `batch` and `stream` methods, so parts compose. Its
> value is breadth of integrations; its risk is code you did not write making choices for you.

### The pieces

LangChain is three layers of packages, and knowing which is which saves confusion when you read
documentation or examples of different ages:

- **`langchain-core`** defines the interfaces: messages, prompt templates, output parsers, tools,
  retrievers, and the chat-model interface that every integration implements. Its central abstraction is
  the **Runnable**: anything with `invoke`, `batch`, `stream` and their async twins. Runnables compose
  with the `|` operator into chains (the LangChain Expression Language, LCEL), and the composed chain
  gets batching, streaming and async for free.
- **Integration packages** (`langchain-openai`, `langchain-anthropic`, `langchain-qdrant`, and many more)
  implement the interfaces for one provider or store each, versioned separately.
- **`langchain`** itself (version 1.x) provides the high-level pieces: `init_chat_model`, which creates a
  chat model from a `"provider:model"` string, and `create_agent`, a tool-calling agent built on LangGraph
  with a middleware system. The pre-1.0 chains (`RetrievalQA`, `LLMChain` and their relatives) live on in
  `langchain-classic` for old code; do not start new code with them.

### Runnables: templates, chains, batch and stream

```python
"""lc_basics.py — LangChain's core: a chat model, a prompt template, a chain, batch and stream."""
import os
import time

from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

llm = init_chat_model("openai:" + os.environ.get("MODEL", "qwen2.5-0.5b-instruct"),   # or "anthropic:..."
                      base_url=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8001/v1"),
                      api_key=os.environ.get("OPENAI_API_KEY", "local"), max_tokens=40)
prompt = ChatPromptTemplate.from_messages([
    ("system", "Translate the user's text into {language}. Reply with the translation only."),
    ("human", "{text}")])
chain = prompt | llm | StrOutputParser()               # each step is a Runnable: invoke, batch, stream

print("prompt the model sees:", prompt.invoke({"language": "French", "text": "Good morning"}).to_messages())
print("invoke:", chain.invoke({"language": "French", "text": "Good morning"}))
inputs = [{"language": lang, "text": "Thank you very much"} for lang in ("French", "German", "Spanish")]
start = time.perf_counter()
print("batch:", chain.batch(inputs, config={"max_concurrency": 3}), f"({time.perf_counter() - start:.1f} s)")
print("stream:", end=" ")
for piece in chain.stream({"language": "Italian", "text": "See you tomorrow"}):
    print(piece, end="|", flush=True)
print()
```

Output from our run:

```text
prompt the model sees: [SystemMessage(content="Translate the user's text into French. Reply with the translation only.", additional_kwargs={}, response_metadata={}, id='lc_775d7377-69a4-4b00-a0d5-c28529231ead'), HumanMessage(content='Good morning', additional_kwargs={}, response_metadata={}, id='lc_19f5662e-9a17-4b07-b5fc-7ac7493ea302')]
invoke: Bonjour
batch: ['Merci beaucoup.', 'Danke sehr.', 'Gracias muy mucha'] (3.1 s)
stream: V|ai| con| te| dom|ani|||||
```

- **The template is inspectable.** `prompt.invoke(...)` shows the exact messages the model will receive,
  with the variables filled in. When a chain misbehaves, print this first; most "the model ignored my
  instructions" bugs are a variable that was never substituted or a message in the wrong role.
- **`batch` overlapped nothing here.** The three requests went out on three threads, but our local server
  serializes generation (§7.2), so they took the time of three calls in a row. Against a hosted API, which
  serves requests concurrently, the same call returns in roughly the time of the slowest request.
  `max_concurrency` is what keeps a large batch inside your rate limit.
- **Streaming yields tokens, then empty strings.** The pieces arrive as the model produces them
  ("V", "ai", " con", ...). The trailing empty pieces come from chunks that carry no text, such as the
  one with the finish reason. Code that renders or counts pieces should skip them.
- **The plumbing worked; the translations did not all.** "Gracias muy mucha" and "Vai con te domani" are
  not what a Spanish or Italian speaker would say. A framework moves text between components. It does
  not make a 0.5-billion-parameter model a translator, and only an evaluation tells you whether the model
  behind the chain is good enough.

### Structured output and tools

Two methods on every chat model cover most application needs. `with_structured_output(Model)` returns a
runnable that produces validated Pydantic objects; its `method` argument decides how they are requested:
`"json_schema"` (the provider's native structured output, the default for `ChatOpenAI`),
`"function_calling"` (a forced tool call whose arguments are the object) or `"json_mode"` (JSON
without a schema, plus instructions in the prompt). The method matters, because a provider or local
server may support one and not another, and because the methods differ in what the model sees.
`bind_tools(tools)` attaches tool schemas, built by the `@tool` decorator from a function's type hints
and docstring, and the model's reply then carries `tool_calls`. The five-ways application of §7.14 uses
`with_structured_output` in a three-step chain; here is the agent side.

### Agents with middleware

`create_agent` runs the loop of §4.6 (model, tool calls, results, model again) as a LangGraph graph, so
it inherits LangGraph's persistence and streaming. What makes it useful in production is **middleware**:
classes that hook into the loop before or after each model call (`before_model`, `after_model`), around
it (`wrap_model_call`) or around each tool call (`wrap_tool_call`). LangChain ships middleware for call
limits, retries, model fallback, conversation summarization, PII redaction, human approval of tool calls
and tool selection; your own middleware handles logging, routing or policy checks in one place instead of
in every agent.

```python
"""lc_agent.py — a LangChain 1.x agent: a tool, middleware for limits and timing, memory per thread."""
import os
import time

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

ORDERS = {"A-1042": {"status": "shipped", "carrier": "DHL", "expected_delivery": "2026-12-09"}}


@tool
def get_order_status(order_id: str) -> dict:
    """Look up the shipping status of an order by its ID, for example B-7731."""
    return ORDERS.get(order_id, {"error": f"no order with id {order_id}"})


class Timing(AgentMiddleware):
    """Middleware wraps every model call: logging, retries, redaction and routing all hook in here."""

    def wrap_model_call(self, request, handler):
        start = time.perf_counter()
        response = handler(request)
        print(f"    [model call: {len(request.messages)} messages in, {time.perf_counter() - start:.2f} s]")
        return response


model = ChatOpenAI(model=os.environ.get("MODEL", "qwen2.5-0.5b-instruct"),
                   base_url=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8001/v1"),
                   api_key=os.environ.get("OPENAI_API_KEY", "local"), timeout=60)
agent = create_agent(
    model, tools=[get_order_status],
    system_prompt="You are the support assistant of an online shop. "
                  "Use tools for order data; never guess it.",
    middleware=[Timing(), ModelCallLimitMiddleware(run_limit=4), ToolCallLimitMiddleware(run_limit=3)],
    checkpointer=InMemorySaver())                       # conversation state per thread_id
config = {"configurable": {"thread_id": "customer-42"}}

for question in ("Where is my order A-1042?", "Which carrier has it?"):
    print(f"user: {question}")
    result = agent.invoke({"messages": [{"role": "user", "content": question}]}, config)
    for message in result["messages"][-3:]:
        calls = getattr(message, "tool_calls", None)
        print(f"  {type(message).__name__}: {calls if calls else message.content}")
print("messages stored for this thread:", len(agent.get_state(config).values["messages"]))
```

Output from our run:

```text
user: Where is my order A-1042?
    [model call: 1 messages in, 4.83 s]
    [model call: 3 messages in, 6.02 s]
  AIMessage: [{'name': 'get_order_status', 'args': {'order_id': 'A-1042'}, 'id': 'call_b1ee727db932', 'type': 'tool_call'}]
  ToolMessage: {"status": "shipped", "carrier": "DHL", "expected_delivery": "2026-12-09"}
  AIMessage: Your order A-1042 has been shipped. It is expected to arrive by December 9, 2026.
user: Which carrier has it?
    [model call: 5 messages in, 3.55 s]
  AIMessage: Your order A-1042 has been shipped. It is expected to arrive by December 9, 2026.
  HumanMessage: Which carrier has it?
  AIMessage: The carrier for your order A-1042 is DHL.
messages stored for this thread: 6
```

- **The middleware saw every model call.** Three calls in two turns, with their input sizes and times
  (4.83, 6.02 and 3.55 s), came from one class of a dozen lines; the same hook is where logging, retries,
  redaction and routing go. The system prompt is passed separately, so the first call shows one message.
  The call limits never triggered here; they are the safety net for the run that loops (§9.4).
- **Memory comes from the checkpointer.** The second question, "Which carrier has it?", arrived with the
  first turn's four messages restored for `thread_id` "customer-42", so the model resolved "it" to A-1042
  and answered "DHL" from the earlier tool result, with one call and no new tool call. Six messages were
  stored at the end: two questions, the tool call, its result and two answers.
- **Remembered results can go stale.** Answering from history saved a call here, and would give an old
  status for data that changes by the minute. For volatile data, tell the model to look it up again, or
  keep tool results out of long-term history (§9.8).
- **`InMemorySaver` is for development.** It loses every conversation on restart and is not shared between
  replicas; production agents use a database-backed checkpointer, such as LangGraph's Postgres saver
  (§9.9).

### Using LangChain well

- **Use the interfaces, not the kitchen sink.** Chat models, prompt templates, tools, structured output
  and `create_agent` are stable and useful. Wrap your own retrieval and business logic as plain
  functions (as `RunnablePassthrough.assign` does in §7.14) instead of rewriting them as LangChain
  classes.
- **Turn on tracing from day one.** With `LANGSMITH_TRACING=true` and an API key, every run, its prompts,
  tool calls, tokens and latencies appear in LangSmith; OpenTelemetry exporters exist for other backends.
  Without tracing, you are debugging a chain you cannot see.
- **Pin versions and read the changelog before upgrading.** Integration packages move independently of
  `langchain-core`; upgrade them together and run your evaluation set after every upgrade (§12.9).
- **Test without a model.** `langchain_core.language_models.fake_chat_models` provides fake chat
  models that return scripted messages, for unit tests of chains and agents.

> [!WARNING]
> **Common mistakes**
> - **Following pre-1.0 tutorials.** Code with `LLMChain`, `initialize_agent` or `RetrievalQA` is from the
>   old API; it now needs `langchain-classic` and teaches patterns that `create_agent` and LCEL replaced.
> - **Letting the framework choose the structured-output method silently.** Set `method=` explicitly,
>   and check what reaches the model (§7.14).
> - **Unbounded agents.** Without call limits, a confused model can loop until it hits a token or cost
>   ceiling; add `ModelCallLimitMiddleware` and `ToolCallLimitMiddleware` to every agent.

> **Key takeaways**
> - Print `prompt.invoke(...)` first when a chain misbehaves: most "the model ignored my instructions"
>   bugs are a variable never substituted or a message in the wrong role.
> - `batch` only overlaps requests if the server serves them concurrently; `max_concurrency` keeps large
>   batches within rate limits.
> - Agent middleware sees every model call: one dozen-line class logged three calls with their sizes and
>   times. It is where logging, retries, redaction and call limits belong.
> - Memory comes from a checkpointer keyed by `thread_id`; `InMemorySaver` is for development only.
>   Remembered tool results go stale, so re-fetch volatile data.
> - A framework moves text between components; it does not make a weak model good. Only an evaluation
>   tells you that.

---

## 7.7 LangGraph: Control Flow You Can See

> **In plain words.** A chain runs steps in a fixed order, and an agent lets the model choose the next
> step. LangGraph sits between them: you draw the workflow as a graph of steps over a shared, typed state,
> with explicit branches and loops that *your code* decides, and a checkpointer saves the state after
> every step, so a workflow can be resumed, inspected or paused for a human.

A chain runs its steps in a fixed order; an agent lets the model choose the next step. Many production
workflows need something in between: a fixed set of steps with **explicit branches and loops** that your
code decides, such as "check the answer, and if the check fails, widen the search and try again", plus
**durability**, so that a long workflow survives a crash or waits days for a human approval. LangGraph
models such a workflow as a graph over a typed **state**:

- **State** is a `TypedDict` (or Pydantic model) that every node reads.
- **Nodes** are functions that receive the state and return a partial update.
- **Edges** connect nodes, statically or through a **conditional edge** whose function returns the name
  of the next node.
- A **checkpointer** saves the state after every step, keyed by a `thread_id`. That one mechanism gives
  conversation memory, resumption after failure, inspection of past states, and human-in-the-loop
  interrupts.

This section is an overview; Chapter 9 covers LangGraph in depth (§9.10, §9.11). The example turns the
RAG answer of §7.14 into a graph with a grounding check: if the answer's words do not appear in a
passage it cites, search again with twice as many passages, once.

```mermaid
flowchart LR
    S(["START"]) --> R["retrieve<br/>k passages"]
    R --> G["generate<br/>Answer + sources"]
    G -- "supported, or<br/>second attempt" --> E(["END"])
    G -- "not supported" --> W["widen<br/>k = k + 3"]
    W --> R
```

*Figure 7.3 — The checked RAG graph. The loop is visible in the graph, bounded by the state, and every
step is checkpointed.*

The route out of `generate` is decided by code, not by the model: a cheap test of whether the answer
appears in a passage it cites. The `attempts` counter in the state bounds the loop.

```python
"""lg_rag.py — RAG as a LangGraph state machine: retrieve, answer, check the citation, widen and retry."""
import os
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from openai import LengthFinishReasonError, OpenAI

from kb import QUESTIONS, SYSTEM, Answer, is_correct, normalize, search, user_message

client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8001/v1"),
                api_key=os.environ.get("OPENAI_API_KEY", "local"), timeout=60)
MODEL = os.environ.get("MODEL", "qwen2.5-0.5b-instruct")
CUT_OFF = []                                            # questions whose reply hit max_tokens


class State(TypedDict):
    question: str
    k: int
    passages: list[str]
    answer: Answer | None
    attempts: int


def retrieve(state: State) -> dict:
    return {"passages": search(state["question"], k=state["k"])}


def generate(state: State) -> dict:
    try:
        completion = client.chat.completions.parse(
            model=MODEL, response_format=Answer, max_tokens=150,  # bound it: a runaway string never ends
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": user_message(state["question"], state["passages"])}])
        answer = completion.choices[0].message.parsed
    except LengthFinishReasonError:                     # cut off: no valid JSON, so no answer this time
        CUT_OFF.append(state["question"])
        answer = Answer(answer="", sources=[])          # unsupported, so the graph widens and retries
    return {"answer": answer, "attempts": state["attempts"] + 1}


def supported(state: State) -> bool:
    """A cheap grounding check: the answer's words appear in a passage it cites."""
    a = state["answer"]
    return any(1 <= s <= len(state["passages"]) and normalize(a.answer)
               and normalize(a.answer) in normalize(state["passages"][s - 1]) for s in a.sources)


def route(state: State) -> str:
    return "done" if supported(state) or state["attempts"] >= 2 else "widen"


def widen(state: State) -> dict:
    return {"k": state["k"] + 3}                        # second attempt: six passages instead of three


graph = StateGraph(State)
graph.add_node("retrieve", retrieve)
graph.add_node("generate", generate)
graph.add_node("widen", widen)
graph.add_edge(START, "retrieve")
graph.add_edge("retrieve", "generate")
graph.add_conditional_edges("generate", route, {"done": END, "widen": "widen"})
graph.add_edge("widen", "retrieve")
serde = JsonPlusSerializer(allowed_msgpack_modules=[("kb", "Answer")])   # types the checkpoints may restore
app = graph.compile(checkpointer=InMemorySaver(serde=serde))

if __name__ == "__main__":
    first_try, final, retried = [], [], 0
    for n, q in enumerate(QUESTIONS):
        config = {"configurable": {"thread_id": f"q{n}"}}
        state = app.invoke({"question": q["question"], "k": 3, "attempts": 0, "answer": None}, config)
        history = [s.values for s in app.get_state_history(config) if s.values.get("answer")]
        first = history[-1]["answer"]                   # history is newest first
        first_try.append(is_correct(first.answer, q["answers"]))
        final.append(is_correct(state["answer"].answer, q["answers"]))
        retried += state["attempts"] > 1
    print(f"{len(QUESTIONS)} questions: retried {retried}; "
          f"correct after the first attempt {sum(first_try)}, after the graph {sum(final)}; "
          f"replies cut off by max_tokens: {len(CUT_OFF)} ({len(set(CUT_OFF))} questions)")
    config = {"configurable": {"thread_id": "demo"}}
    for update in app.stream({"question": QUESTIONS[0]["question"], "k": 3, "attempts": 0, "answer": None},
                             config, stream_mode="updates"):
        node, values = next(iter(update.items()))
        print(f"  {node}: {sorted(values)}")
    print("checkpoints stored for the demo thread:", len(list(app.get_state_history(config))))
```

Output from our run:

```text
50 questions: retried 8; correct after the first attempt 33, after the graph 34; replies cut off by max_tokens: 1 (1 questions)
  retrieve: ['passages']
  generate: ['answer', 'attempts']
checkpoints stored for the demo thread: 4
```

- **The loop paid for itself barely.** The grounding check failed for 8 of the 50 questions, and the
  second attempt with six passages turned one of them into a correct answer: 33 correct after the first
  attempt, 34 after the graph, for 8 extra model calls (16% more). Whether that trade is worth it is a
  measurement, not a property of the pattern; with a stronger model or a better check it can be.
- **The check is a heuristic.** "The answer's words appear in a passage it cites" rejects a correct
  answer phrased differently, and accepts a wrong one copied from the right passage. It is cheap, which is
  why it can run on every request, but it is not an evaluation; Chapter 6 discusses stronger grounding
  checks (§6.13) and Chapter 12 measures them.
- **A cut-off reply now takes the graph's normal path.** The model is asked for JSON, and one reply ran
  into `max_tokens=150` before closing it. The server reports such replies with `finish_reason="length"`,
  the SDK's `parse` raises `LengthFinishReasonError` instead of parsing broken JSON, and the node turns
  that into an empty answer, which fails the check and triggers the wider retry. Before the server's fix
  described in §7.2, the same reply was reported as `"stop"`, the SDK tried to parse the truncated JSON,
  and the whole run crashed on a validation error: the finish reason is what lets a client tell an
  unfinished reply from an invalid one.
- **Every step was checkpointed.** The demo thread stored four checkpoints for its two node runs, so any
  intermediate state can be inspected, replayed or resumed (§9.9). The `JsonPlusSerializer` is created
  with `allowed_msgpack_modules`, the list of custom types it may restore from a checkpoint: by default
  LangGraph restores any type and logs a warning, and restoring arbitrary types from a store an attacker
  can write to is the same risk as unpickling untrusted data. Setting `LANGGRAPH_STRICT_MSGPACK=true`
  restricts it to a built-in list of safe types.

### When a graph is the right tool

- **Use a chain** when the steps are fixed and linear. A graph adds ceremony and nothing else.
- **Use an agent** (`create_agent`, §7.6) when the model should decide which tools to call and when to
  stop, and the risk of a wrong choice is acceptable.
- **Use a graph** when your code should decide the control flow: verification loops, branches on
  classifier output, parallel steps that join, workflows that pause for approval and resume later, or
  multi-agent systems whose hand-offs must be explicit. The checkpointer is often the deciding feature:
  `InMemorySaver` for tests, `PostgresSaver` (`langgraph-checkpoint-postgres`) in production.

> [!NOTE]
> A node can run again from its start when a workflow resumes after an interrupt or a failure. Make side
> effects in nodes idempotent (an idempotency key on a payment, an upsert instead of an insert), as
> Chapter 9 discusses (§9.11).

> **Key takeaways**
> - Use a **chain** for fixed, linear steps; an **agent** when the model should pick tools and the risk of
>   a wrong choice is acceptable; a **graph** when your code should decide the control flow (verification
>   loops, branches, approvals, multi-agent hand-offs).
> - The citation-checking graph re-tried 8 of 50 questions and fixed 1 of them, for 16% more model calls.
>   Whether a loop pays is a measurement, not a property of the pattern.
> - `finish_reason="length"` lets a client tell an unfinished reply from an invalid one; handle it
>   explicitly.
> - Nodes can re-run on resume, so make side effects idempotent; restrict which types a checkpoint may
>   restore.

---

## 7.8 LlamaIndex

> **In plain words.** LlamaIndex specializes in getting your data into a form an LLM can use: readers for
> many sources, node parsers that split documents, indexes, retrievers and query engines that turn
> retrieved text into an answer. You can use its whole path from files to answers, or plug your own
> retriever into its answer-synthesis step.

LlamaIndex started as a library for connecting language models to data, and its center of gravity is
still there: **loading, parsing, chunking, indexing and querying documents**. Its vocabulary maps onto
Chapter 6's pipeline:

| LlamaIndex | Chapter 6 |
|---|---|
| `Document`, readers (`SimpleDirectoryReader`, hundreds of connectors on LlamaHub) | ingestion and parsing (§6.3–6.4) |
| `Node`, node parsers (`SentenceSplitter`, semantic and hierarchical parsers) | chunks and chunking (§6.6), parent–child (§6.15) |
| `VectorStoreIndex`, vector store integrations | embedding and storage (§6.7) |
| retrievers, node postprocessors (rerankers, filters) | retrieval, reranking (§6.8–6.11) |
| response synthesizers, query engines, chat engines | context assembly and generation (§6.12–6.13) |
| workflows (event-driven steps), agents | agentic RAG (§6.18) |

The core package (`llama-index-core`) holds the abstractions, and each model, embedding provider and
vector store is a separate integration package (`llama-index-llms-openai-like`,
`llama-index-embeddings-huggingface`, `llama-index-vector-stores-qdrant`, ...). Global defaults live in
`Settings`; components also accept them as arguments, which is better in services with more than one
configuration.

### The framework's own path

The listing below uses LlamaIndex the way its documentation starts: documents in, a splitter, a vector
index with a local embedding model, and a query engine with the default prompts. It also prints the
default question-answering prompt, which is the text the model actually receives around your question.

```python
"""li_index.py — LlamaIndex's own path: documents, a splitter, a vector index, a query engine, a prompt."""
import time

from huggingface_hub.constants import HF_HUB_CACHE
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from app_llamaindex import llm                          # the OpenAILike client of §7.14
from kb import KB, QUESTIONS, is_correct

Settings.llm = llm
Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5", device="cpu", cache_folder=HF_HUB_CACHE,   # not LlamaIndex's own
    query_instruction="Represent this sentence for searching relevant passages: ")   # see §7.13

start = time.perf_counter()
documents = [Document(text=p["text"], metadata={"title": p["title"]}) for p in KB["paragraphs"]]
index = VectorStoreIndex.from_documents(documents, transformations=[SentenceSplitter(chunk_size=256,
                                                                                     chunk_overlap=32)])
print(f"{len(documents):,} documents -> {len(index.docstore.docs):,} nodes, indexed in "
      f"{time.perf_counter() - start:.0f} s")

engine = index.as_query_engine(similarity_top_k=3)
template = engine.get_prompts()["response_synthesizer:text_qa_template"]
print("the default question-answering prompt:\n" + template.get_template())

answers = [engine.query(q["question"]) for q in QUESTIONS]
correct = sum(is_correct(str(a), q["answers"]) for a, q in zip(answers, QUESTIONS))
print(f"default prompt, top 3 by bge-small: {correct}/{len(QUESTIONS)} correct")
print("example:", QUESTIONS[0]["question"], "->", str(answers[0]).strip()[:80],
      "| sources:", [n.metadata["title"] for n in answers[0].source_nodes])
```

Output from our run:

```text
1,204 documents -> 1,342 nodes, indexed in 86 s
the default question-answering prompt:
Context information is below.
---------------------
{context_str}
---------------------
Given the context information and not prior knowledge, answer the query.
Query: {query_str}
Answer:
default prompt, top 3 by bge-small: 32/50 correct
example: What part of France were the Normans located? -> The Normans were located in the region of Upper Normandy. | sources: ['Normans', 'Normans', 'Normans']
```

- **Read the default prompt before you ship it.** The question-answering template asks the model to answer
  from the context "and not prior knowledge", and says nothing else: no answer length, no format, no
  citations, and no instruction for the case where the context does not contain the answer. Every
  framework ships defaults like this. `get_prompts()` shows them and `update_prompts()` replaces them;
  §7.14's LlamaIndex application replaces this one with the shared system prompt.
- **32 of 50 is not comparable with §7.14.** This run used LlamaIndex's own path: dense retrieval with
  bge-small over 256-token chunks, the default prompt and a free-text answer. The five applications of
  §7.14 share BM25 retrieval, one prompt and a structured answer. Compare frameworks only with everything
  except the framework held fixed, which is what §7.14 does.
- **The splitter barely split.** 1,204 paragraphs became 1,342 nodes, because most SQuAD paragraphs fit in
  256 tokens. Indexing took 86 s, almost all of it computing 1,342 embeddings on the CPU.
- **All three sources came from one article.** For a question about the Normans, the three nearest chunks
  were all from "Normans", which is fine for a single-article question and a weakness for questions that
  need several documents (§6.16).
- **`cache_folder` avoids a second copy of the model.** By default LlamaIndex's `HuggingFaceEmbedding`
  stores models in its own cache directory, not in the Hugging Face cache that the rest of this chapter
  uses, so it would download bge-small again and fail in offline mode. Pointing `cache_folder` at
  `HF_HUB_CACHE` reuses the copy every other library shares.

### Your retriever, LlamaIndex's synthesis

When the retrieval already exists, whether a search service, a SQL query or Chapter 6's hybrid
retriever, subclass `BaseRetriever` and implement `_retrieve`, which returns nodes with scores. Everything
downstream (postprocessors, response synthesis, query engines, evaluation) then works unchanged. The
five-ways application in §7.14 does exactly that, passing its own prompt as `text_qa_template` and a
Pydantic model as `output_cls`.

> [!WARNING]
> **Common mistakes**
> - **Accepting the defaults unread.** The default prompts, chunk size and response mode (`compact`,
>   which packs as many chunks as fit into each call and refines across calls when they do not) decide
>   your answers. Print them with `get_prompts()` and set them deliberately.
> - **Re-indexing on every start.** `VectorStoreIndex.from_documents` embeds everything; persist the index
>   (`index.storage_context.persist()`) or use an external vector store, and ingest incrementally (§6.3).
> - **Forgetting to declare what the server supports.** For an OpenAI-compatible server, `OpenAILike`
>   does not know whether the model supports tools or JSON-schema output. With
>   `should_use_structured_outputs=True` it sends a `response_format` schema. With
>   `is_function_calling_model=True` it forces a tool call (`tool_choice="required"`). With neither,
>   structured output falls back to prompting for JSON and parsing the reply.

> **Key takeaways**
> - Read the default prompts with `get_prompts()` before shipping: the default question-answering template
>   said nothing about length, format, citations or what to do when the answer is missing.
> - A framework's own path changes many things at once (retriever, chunking, prompt, output format), so
>   its score is not comparable with another setup. Compare frameworks only with everything else held
>   fixed (§7.14).
> - Point `HuggingFaceEmbedding(cache_folder=...)` at the shared Hugging Face cache, or it downloads
>   models again and fails offline.

---

## 7.9 Haystack

> **In plain words.** Haystack builds applications from typed components connected into pipelines. The
> connections are checked when you make them, and a whole pipeline, with every setting, can be saved as
> YAML, reviewed in a pull request and loaded elsewhere. It suits teams that want explicit, reviewable
> wiring.

Haystack (by deepset) builds applications from **components** connected into **pipelines**. A component
is a class with a `run` method whose inputs and outputs are declared; a pipeline is a directed graph of
components, validated when you connect them (an output of type `list[str]` cannot feed an input that
expects `list[Document]`) and executed in dependency order, with loops and branches allowed. The design
choices that set Haystack apart are explicitness and **serialization**: a pipeline, with every component's
settings, can be saved as YAML, reviewed in a pull request, and loaded elsewhere.

The core package (`haystack-ai`) includes document stores, BM25 and embedding retrievers for its
in-memory store, prompt builders, OpenAI generators and embedders, splitters, cleaners, joiners and an
`Agent` component; integrations for other model providers and vector stores ship as separate packages
(`haystack_integrations.*`). §7.14 builds the five-ways application as a three-component pipeline: a
custom retriever component wrapping our search function, a `ChatPromptBuilder` with a Jinja template, and
an `OpenAIChatGenerator` pointed at the local server. Here is what you can do with such a pipeline as an
object:

```python
"""hs_pipeline.py — a Haystack pipeline as data: inspect it, save it as YAML, load it back, run both."""
from haystack import Pipeline

from app_haystack import pipeline                      # retriever -> prompt builder -> generator
from kb import QUESTIONS

print("components:", list(pipeline.graph.nodes))
print("connections:", [(a, b, d["from_socket"].name, d["to_socket"].name)
                       for a, b, d in pipeline.graph.edges(data=True)])
yaml_text = pipeline.dumps()                            # the whole pipeline, component settings included
print(f"YAML: {len(yaml_text.splitlines())} lines; the generator's settings:")
print("\n".join(line for line in yaml_text.splitlines() if "api_base_url" in line or "model:" in line))
restored = Pipeline.loads(yaml_text, allowed_modules=["app_haystack"])   # our component's module, trusted

question = QUESTIONS[0]["question"]
inputs = {"retriever": {"question": question}, "prompt": {"question": question}}
for name, p in (("original", pipeline), ("restored", restored)):
    print(f"{name}: {p.run(inputs)['llm']['replies'][0].text}")
```

Output from our run:

```text
components: ['retriever', 'prompt', 'llm']
connections: [('retriever', 'prompt', 'passages', 'passages'), ('prompt', 'llm', 'prompt', 'messages')]
YAML: 79 lines; the generator's settings:
      api_base_url: http://127.0.0.1:8001/v1
      model: qwen2.5-0.5b-instruct
original: {"answer": "France", "sources": [1]}
restored: {"answer": "France", "sources": [1]}
```

- **The wiring is inspectable.** The graph lists three components and two connections, each from a named
  output socket to a named input socket: the retriever's `passages` into the prompt builder, the builder's
  `prompt` into the generator's `messages`. A test can assert on that structure, and a reviewer can read
  it without running anything.
- **The YAML holds the settings, not the secrets.** The 79 lines include the generator's base URL and
  model, so a change of model shows up in a pull request as a one-line diff. The API key is not in them:
  Haystack serializes a secret read from an environment variable as the variable's *name*, and refuses to
  serialize a secret given as a literal token. That is also why `app_haystack.py` sets `OPENAI_API_KEY` to
  a placeholder when it is missing: the generator reads the key from the environment and fails without it,
  even against a local server that ignores keys.
- **Loading a pipeline imports code, so Haystack restricts what it may import.** A YAML file names the
  classes of its components, and loading it imports their modules. By default only Haystack's own packages
  and a few standard-library type modules may be imported; our custom retriever lives in `app_haystack`,
  so the call allows that module explicitly. The environment variable `HAYSTACK_DESERIALIZATION_ALLOWLIST`
  extends the list process-wide, and `HAYSTACK_UNSAFE_DESERIALIZATION=1` switches every check off, which
  is only acceptable when every pipeline the process loads is trusted. Treat pipeline files like code:
  review them and load them only from sources you control.
- **The round trip preserved behavior.** The original and the restored pipeline gave the same answer,
  France with passage 1 as its source; with greedy decoding, identical output is a meaningful check that
  nothing was lost in the YAML.

### Using Haystack well

- **Write components for your own logic.** A component is a decorated class with typed outputs; wrapping
  an existing function, as `KBRetriever` does, takes six lines and makes it a first-class pipeline step.
- **Keep secrets serializable.** `Secret.from_env_var("OPENAI_API_KEY")` serializes as a reference to the
  variable; `Secret.from_token(...)` holds the value and refuses to be serialized, by design.
- **Version the YAML.** A serialized pipeline is a reviewable artifact: diff it between releases, and
  load the same file in tests and production.
- **Use the tracing hooks.** Haystack emits spans for every component run to OpenTelemetry, Datadog or
  Langfuse backends, which shows where time goes in a long pipeline.

> **Key takeaways**
> - The pipeline graph is inspectable: named output sockets connect to named input sockets, so tests and
>   reviewers can check the wiring without running it.
> - The YAML stores settings, not secrets: a secret read from an environment variable is saved as the
>   variable's name.
> - Loading a pipeline imports code, so treat pipeline files like code: Haystack only imports allowed
>   modules, and you should load files only from sources you control.
> - The save-and-load round trip gave the same answer, which is a meaningful check under greedy decoding.

---

## 7.10 Pydantic AI

> **In plain words.** Pydantic AI brings FastAPI's style to agents: types first. An agent declares the
> type of its dependencies (the database, the current user) and of its output, and a type checker verifies
> that tools, instructions and callers agree. Tools receive the dependencies from your code, never from
> the model's arguments, which makes permission checks natural.

Pydantic AI, from the team behind Pydantic, brings the style of FastAPI to agents: **types first**. An
`Agent` is parameterized by the type of its **dependencies** (what tools need at run time: a database
session, an HTTP client, the current user) and the type of its **output**, and type checkers verify that
tools, instructions and callers agree. Its building blocks:

- **`Agent(model, deps_type=..., output_type=..., instructions=...)`**, run with `run_sync`, `run`
  (async) or `run_stream`.
- **Tools** registered with `@agent.tool`, whose first argument `RunContext[Deps]` carries the
  dependencies, so that a tool reads the current user from the context rather than from model-supplied
  arguments (§9.16).
- **Output types**: a Pydantic model or other type, requested by default through an *output tool* the
  model must call (`ToolOutput`), or through the provider's native JSON-schema output (`NativeOutput`), or
  through prompting (`PromptedOutput`). Validation failures are sent back to the model for a retry.
- **Testing models**: `TestModel` calls every tool with generated arguments and needs no network;
  `FunctionModel` lets a test script the model's replies.
- **Observability** through OpenTelemetry, with first-class support in Pydantic Logfire.

```python
"""pai_agent.py — Pydantic AI: typed dependencies, a tool, usage accounting, a test that needs no model."""
from dataclasses import dataclass

from pydantic_ai import Agent, RunContext
from pydantic_ai.models.test import TestModel

from app_pydantic_ai import model                      # the local server, as in the five-ways app


@dataclass
class Deps:
    """Whatever the tools need at run time: a database session, an HTTP client, the current user."""
    orders: dict
    customer_id: str


agent = Agent(model, deps_type=Deps, output_type=str,
              instructions="You are the support assistant of an online shop. "
                           "Use tools for order data; never guess it.")


@agent.tool
def get_order_status(ctx: RunContext[Deps], order_id: str) -> dict:
    """Look up the shipping status of one of the customer's orders by its ID, for example B-7731."""
    order = ctx.deps.orders.get(order_id)
    if order is None or order["customer"] != ctx.deps.customer_id:     # permission check in code (§9.16)
        return {"error": f"no order with id {order_id} for this customer"}
    return {k: v for k, v in order.items() if k != "customer"}


ORDERS = {"A-1042": {"customer": "c-42", "status": "shipped", "carrier": "DHL",
                     "expected_delivery": "2026-12-09"},
          "A-2001": {"customer": "c-7", "status": "processing"}}

if __name__ == "__main__":
    for question in ("Where is my order A-1042?", "Where is my order A-2001?"):
        result = agent.run_sync(question, deps=Deps(ORDERS, customer_id="c-42"))
        print(f"{question}\n  answer: {result.output}\n  usage: {result.usage()}")
        print("  parts:", [type(p).__name__ for m in result.all_messages() for p in m.parts])
    with agent.override(model=TestModel()):     # no network: calls every tool with generated arguments
        result = agent.run_sync("Where is my order?", deps=Deps(ORDERS, customer_id="c-42"))
        print("TestModel run:", result.output)
```

Output from our run:

```text
Where is my order A-1042?
  answer: Your order A-1042 has been shipped. The carrier is DHL and it is expected to be delivered by 2026-12-09.
  usage: RunUsage(input_tokens=485, output_tokens=89, requests=2, tool_calls=1)
  parts: ['UserPromptPart', 'ToolCallPart', 'ToolReturnPart', 'TextPart']
Where is my order A-2001?
  answer: I couldn't find your order with the ID A-2001. Could you please check your order status?
  usage: RunUsage(input_tokens=477, output_tokens=78, requests=2, tool_calls=1)
  parts: ['UserPromptPart', 'ToolCallPart', 'ToolReturnPart', 'TextPart']
TestModel run: {"get_order_status":{"error":"no order with id a for this customer"}}
```

- **Usage covers the whole run.** Each question took two requests (the tool call, then the answer), and
  `result.usage()` adds them up: 485 input and 89 output tokens for the first question. That total, not
  the last request's usage, is what a cost ledger needs (§11.17).
- **The permission check worked, in code.** Order A-2001 exists but belongs to customer c-7. The tool
  compared it with `ctx.deps.customer_id`, which comes from the session rather than from the model, and
  returned "no order ... for this customer"; the model told the user it could not find the order, and the
  other customer's data never entered the context (§9.16). Dependencies are how a typed agent receives the
  identity it must enforce.
- **The message parts show the loop's structure:** the user's prompt, the model's tool call, the tool's
  return and the final text, the same four steps as in §4.6.
- **`TestModel` tests the wiring, not the behavior.** Without any network, it called the tool with a
  generated argument ("a"), which took the permission path and came back as the run's output. That is
  enough to test in CI that the tools are registered, the dependencies arrive and errors are shaped
  correctly; whether a real model calls the right tool needs an evaluation (§9.14).

> [!TIP]
> Put authorization in the dependencies, not in the prompt. The tool above can only return orders that
> belong to `ctx.deps.customer_id`, which comes from the authenticated session; no argument the model
> invents can widen that. Chapter 9 builds on this pattern (§9.16).

> **Key takeaways**
> - `result.usage()` sums every request of a run (two per question here); that total is what a cost ledger
>   needs.
> - Permission checks belong in tools, using identity from `ctx.deps`: another customer's order was
>   refused in code and never entered the context.
> - `TestModel` tests the wiring (tools registered, dependencies arrive, errors shaped) without a network;
>   whether a real model picks the right tool needs an evaluation.
> - By default Pydantic AI returns structured output through a tool call; `NativeOutput(...)` switches to
>   JSON-schema output, and §7.14 shows that the choice changes answers.

---

## 7.11 Hugging Face Transformers in Applications

> **In plain words.** In an application, Hugging Face Transformers runs an open-weight model inside your
> own process, for a job too small for a serving engine or a hosted API: a classifier, an extractor, an
> offline batch. A notebook that works and a service that works differ in a few details: pinned model
> revisions, correct padding for batches, and tests that compare batched output with single-prompt output.

Chapters 2 and 3 used Transformers to look inside models: tokenizers, attention, generation, KV caches
and quantization. In an application the library plays a narrower role, running an open-weight model in
your process for a task that does not justify a hosted API or a serving engine: a classifier, an
extractor, a reranker, an offline batch job. Four practices separate a working service from a notebook:

- **Pin the revision.** `from_pretrained(name)` downloads the latest commit of the repository, which its
  owner can change at any time. Pass `revision="<commit hash>"` in production, so that a model update is a
  deliberate change that goes through your evaluation (§12.9), and keep a copy of the weights you serve.
- **Choose dtype and device on purpose.** On a CPU, float32 is usually fastest; bfloat16 weights loaded as
  stored ran 6.2 times slower in Chapter 5. On a GPU, half precision is the norm (§3.10).
- **Batch with left padding.** A decoder-only model generates from the end of its input. In a batch,
  shorter prompts must be padded on the left so that every prompt ends where generation starts.
- **Never `trust_remote_code=True` without reading the code.** That flag runs Python from the model
  repository in your process: review it, pin the revision, and prefer architectures the library
  supports natively.

The listing classifies eight short reviews with the Qwen model, batched three ways, and then repeats the
largest batch with the tokenizer padding on the right.

```python
"""hf_transformers.py — Transformers in an app: left-padded batches, the right-padding bug, pinning."""
import time
from pathlib import Path

import torch
from huggingface_hub import try_to_load_from_cache
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
torch.set_grad_enabled(False)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()   # float32 is fastest on CPU
snapshot = Path(try_to_load_from_cache(MODEL, "config.json")).parent   # .../snapshots/<commit hash>
print("pin this revision in production:", snapshot.name)

REVIEWS = ["Arrived broken and support never answered.", "Exactly as described, works perfectly.",
           "Battery died after two days.", "Great value, I would buy it again.",
           "The strap snapped on day one, very disappointing.", "Fast delivery and lovely packaging.",
           "Stopped charging within a week.", "My kids love it!"]
TRUTH = ["negative", "positive"] * 4
SYSTEM = "Classify the review as positive or negative. Reply with one word."


def classify(tok, texts, batch_size):
    out = []
    for i in range(0, len(texts), batch_size):
        prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                            {"role": "user", "content": t}],
                                           add_generation_prompt=True, tokenize=False)
                   for t in texts[i:i + batch_size]]
        batch = tok(prompts, return_tensors="pt", padding=True)
        ids = model.generate(**batch, max_new_tokens=3, do_sample=False, repetition_penalty=1.0,
                             pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(ids[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
    return [o.strip().lower().rstrip(".") for o in out]


left = AutoTokenizer.from_pretrained(MODEL, padding_side="left")    # generation continues from the end
classify(left, REVIEWS[:2], 2)                                      # warm-up
for batch_size in (1, 4, 8):
    start = time.perf_counter()
    labels = classify(left, REVIEWS, batch_size)
    print(f"left padding, batch {batch_size}: {len(REVIEWS) / (time.perf_counter() - start):.1f} reviews/s, "
          f"{sum(a == b for a, b in zip(labels, TRUTH))}/{len(REVIEWS)} correct")

right = AutoTokenizer.from_pretrained(MODEL, padding_side="right")  # the default for many tokenizers
labels = classify(right, REVIEWS, 8)
print(f"right padding, batch 8: {sum(a == b for a, b in zip(labels, TRUTH))}/{len(REVIEWS)} correct; "
      f"outputs {labels}")

chat = pipeline("text-generation", model=model, tokenizer=left)   # convenience wrapper over the same model
reply = chat([{"role": "user", "content": "Name one use of embeddings in five words."}], max_new_tokens=12,
             do_sample=False, repetition_penalty=1.0)
print("pipeline:", reply[0]["generated_text"][-1])
```

Output from our run:

```text
[transformers] A decoder-only architecture is being used, but right-padding was detected! For correct generation results, please set `padding_side='left'` when initializing the tokenizer.
pin this revision in production: 7ae557604adf67be50417f59c2c2f167def9a775
left padding, batch 1: 1.3 reviews/s, 8/8 correct
left padding, batch 4: 3.2 reviews/s, 8/8 correct
left padding, batch 8: 4.0 reviews/s, 8/8 correct
right padding, batch 8: 1/8 correct; outputs ['human', 'human', 'human', 'human', 'negative', 'human', 'human', 'human']
pipeline: {'role': 'assistant', 'content': 'Embeddings are used in five words to represent the process of'}
```

- **Batching tripled throughput on a CPU.** Eight reviews one at a time ran at 1.3 reviews per second;
  in one batch of eight, at 4.0. Each forward pass reads every weight once, so a batch shares that cost
  across all of its prompts. GPUs gain far more from batching than CPUs do (§11.11).
- **Right padding broke seven of eight answers.** With padding on the right, every prompt shorter than
  the longest one ends in padding tokens, and the model generates after them. It saw what looked like a
  finished conversation, and continued with "human", the start of a new turn. The one correct answer
  came from the longest review ("The strap snapped on day one..."), which needed no padding. Nothing
  raised an exception: the batch returned eight plausible-looking strings, and only a check against known
  labels revealed the problem.
- **The warning appears first in the log, although it was raised during the right-padding run.**
  Transformers did warn, on standard error. Standard error is unbuffered while standard output is
  buffered when written to a file, so the warning overtook the lines printed before it. In a service,
  library warnings go to logs that nobody reads at the time. Set `padding_side="left"` where you create
  the tokenizer and test the batched path against single-prompt results, as the listing does, instead
  of relying on a warning.
- **The revision printed is the commit to pin.** Pass it as `revision=` to every `from_pretrained` call
  in production.

The pipeline's reply ("Embeddings are used in five words to represent the process of") shows two
things. The wrapper returns the whole conversation, with the reply as its last message. And a
0.5-billion-parameter model misreads "in five words" as part of the content. The 12-token limit then
cut it off mid-sentence.

### `pipeline` or explicit code

`pipeline(...)` bundles tokenization, the model call and post-processing for a named task, and it is
the fastest way to try a model. Services usually outgrow it: you want control over batching, padding,
truncation, generation settings, the chat template and the exact output parsing, and you want those
choices visible in your code. Use the pipeline to explore and the explicit `AutoTokenizer` /
`AutoModel...` / `generate` path in production, and for generative models served to many users, a
serving engine with continuous batching (§3.11) rather than `generate` in a web worker.

> [!WARNING]
> **Common mistakes**
> - **Right padding for batched generation.** Transformers logs a warning; the outputs above show why it
>   matters.
> - **Loading the model per request.** Load once at startup (a FastAPI lifespan handler, §11.2) and share
>   it; loading takes seconds and gigabytes.
> - **Unpinned models and tokenizers.** A new commit can change the tokenizer or chat template and break
>   parsing silently.
> - **Sampling by default.** Many models ship a generation config that samples; pass `do_sample=False`
>   where you need repeatable outputs (Chapter 4).

> **Key takeaways**
> - Batching tripled throughput on a CPU (1.3 to 4.0 reviews per second); GPUs gain much more.
> - **Right padding broke 7 of 8 batched answers with no exception**: the model generated after padding
>   tokens. Set `padding_side="left"` for decoder-only generation, and test batched against single
>   results.
> - Library warnings go to logs nobody reads at the time; do not rely on them to catch bugs.
> - Pin `revision=` to a commit in every `from_pretrained` call in production.

---

## 7.12 Hugging Face Datasets

> **In plain words.** Every evaluation in this course starts with `load_dataset`. The Datasets library
> stores data as memory-mapped Arrow files, caches every transformation so re-running a preparation script
> is nearly free, and gives the same interface to data from the Hub, from files or from your own logs. Its
> main job in applications is building evaluation sets that are trustworthy.

Every evaluation in this course starts with `load_dataset`. The library matters to application
engineers for three reasons: it stores data as **Apache Arrow** files on disk, memory-mapped, so a dataset
larger than RAM can be filtered and transformed; it **caches** every transformation under a fingerprint of
the input and the function, so re-running a preparation script is nearly free; and it gives every dataset
the same interface whether it came from the Hub, from Parquet or CSV files, or from your own logs.

```python
"""hf_datasets.py — Datasets for evaluation data: load, filter, map in batches, cache, split, export."""
import time

from datasets import Dataset, load_dataset

squad = load_dataset("rajpurkar/squad_v2", split="validation")          # Arrow on disk, memory-mapped
print(squad)
answerable = squad.filter(lambda r: len(r["answers"]["text"]) > 0)


def add_stats(batch):                                                     # batched: lists in, lists out
    return {"context_words": [len(c.split()) for c in batch["context"]],
            "answer": [a["text"][0] for a in batch["answers"]]}


for attempt in ("first", "second"):
    start = time.perf_counter()
    enriched = answerable.map(add_stats, batched=True)
    print(f"{attempt} map: {time.perf_counter() - start:.2f} s, fingerprint {enriched._fingerprint}")

splits = enriched.shuffle(seed=0).select(range(1000)).train_test_split(test_size=0.2, seed=0)
dev, test = splits["train"], splits["test"]
print(f"dev {len(dev)}, test {len(test)}; titles shared by both: "
      f"{len(set(dev['title']) & set(test['title']))} of {len(set(test['title']))}")
test.select_columns(["id", "title", "question", "answer"]).to_parquet("eval_test.parquet")

stream = load_dataset("parquet", data_files="eval_test.parquet", split="train", streaming=True)
print("streamed rows:", [row["question"][:40] for row in stream.take(2)])
logged = Dataset.from_list([{"question": "Where is my order?", "label": "shipping"},
                            {"question": "I was charged twice", "label": "billing"}])
print(logged.features)
```

Output from our run:

```text
Dataset({
    features: ['id', 'title', 'context', 'question', 'answers'],
    num_rows: 11873
})
first map: 0.29 s, fingerprint ab0a1a998b06ef2e
second map: 0.00 s, fingerprint ab0a1a998b06ef2e
dev 800, test 200; titles shared by both: 35 of 35
streamed rows: ['When did the Plos Pathogens paper come o', 'On what scale would scientists show meas']
{'question': Value('string'), 'label': Value('string')}
```

Three lines of that output carry the lessons of this section.

- **About half of SQuAD 2.0 is unanswerable by design.** The filter kept 5,928 of the 11,873 validation
  questions. An evaluation that silently drops the other half measures a different system from the one
  your users meet; Chapter 6's abstention experiment used both halves for exactly this reason.
- **The second `map` cost nothing.** Both runs printed the same fingerprint, and the second found the
  cached Arrow file instead of recomputing (0.29 s against 0.00 s). The fingerprint is derived from the
  input's fingerprint and a hash of the function and its arguments, so editing `add_stats` produces a new
  fingerprint and a fresh computation; you never have to clear the cache by hand after changing code.
  Caching applies to datasets backed by files on disk: a dataset built in memory, such as `logged`,
  recomputes its transformations every time.
- **Every test article leaked into the dev split.** The random split put questions about all 35 test
  articles on the dev side as well. A retrieval system tuned on that dev split has seen every test
  passage, and its test score says little about articles it has never seen. The first practice below is
  about this.

### Practices for evaluation data

- **Split by the unit that leaks.** A random split of SQuAD questions puts questions about the same
  article on both sides, so a system tuned on the dev split has effectively seen the test articles. Split
  by article, customer, document or time, whichever your production traffic will not share with your
  test set (§12.3).
- **Freeze test sets.** Export them (Parquet, as above), version them with the code, and never edit them
  in place; add a new version instead.
- **Keep provenance in columns.** Source, date, labeler and version as columns survive every `map` and
  `filter`, and let you slice results later.
- **Pin Hub datasets by revision** (`load_dataset(name, revision=...)`), for the same reason as models.
- **Stream what does not fit.** `streaming=True` iterates over remote or local files without
  materializing them, for corpora you only need to pass over once.

> **Key takeaways**
> - About half of SQuAD 2.0's questions are unanswerable by design (5,928 of 11,873 answerable); an
>   evaluation that drops them measures a different system.
> - Cached `map` results are keyed by a fingerprint of the data and the function, so changing the function
>   recomputes automatically.
> - **Split by the unit that leaks**: a random split of questions leaked all 35 test articles into the dev
>   split. Split by article, document or customer.
> - Freeze test sets in version control, keep provenance as columns, and pin Hub datasets by revision.

---

## 7.13 Sentence Transformers in Applications

> **In plain words.** Sentence Transformers produced every embedding and reranker score in Chapters 5
> and 6. In an application the details that go wrong are small and silent: whether the model expects an
> instruction before queries, which similarity function it was trained with, and whether truncating its
> vectors is safe.

Sentence Transformers produced every embedding and cross-encoder score in Chapters 5 and 6. Version 5
and later organize it around three model classes, `SentenceTransformer` (bi-encoders), `CrossEncoder`
(rerankers) and `SparseEncoder` (SPLADE-style sparse models), with role-aware methods: `encode_query` and
`encode_document` apply the model's configured **prompts** for each role, `similarity` uses the model's
configured similarity function, and `CrossEncoder.rank` scores and sorts candidates in one call. The
listing checks the detail that most often goes wrong: whether the query instruction a model needs is
actually applied.

```python
"""st_search.py — Sentence Transformers in an application: query prompts, similarity, reranking, length."""
import time

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from kb import PARAGRAPHS, QUESTIONS

BGE_QUERY = "Represent this sentence for searching relevant passages: "
model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
start = time.perf_counter()
docs = model.encode_document(PARAGRAPHS, batch_size=32, normalize_embeddings=True)
print(f"{len(PARAGRAPHS):,} paragraphs embedded in {time.perf_counter() - start:.0f} s; "
      f"prompts defined by the model's config: {model.prompts or 'none'}")
questions = [q["question"] for q in QUESTIONS]
gold = np.array([q["doc"] for q in QUESTIONS])


def recall_at_1(query_vectors):
    return np.mean(np.argmax(query_vectors @ docs.T, axis=1) == gold)


plain = model.encode_query(questions, normalize_embeddings=True)     # adds a "query" prompt only if defined
explicit = model.encode(questions, prompt=BGE_QUERY, normalize_embeddings=True)
model.prompts = {"query": BGE_QUERY}                                  # fix it once, for every caller
fixed = model.encode_query(questions, normalize_embeddings=True)
print(f"recall@1 on {len(questions)} questions: encode_query as shipped {recall_at_1(plain):.2f}, "
      f"explicit prompt {recall_at_1(explicit):.2f}, "
      f"encode_query after setting model.prompts {recall_at_1(fixed):.2f}")

# Matryoshka-style truncation: fewer dimensions, smaller index, some loss (bge-small was not trained for it).
for dims in (384, 256, 128):
    q = fixed[:, :dims] / np.linalg.norm(fixed[:, :dims], axis=1, keepdims=True)
    d = docs[:, :dims] / np.linalg.norm(docs[:, :dims], axis=1, keepdims=True)
    print(f"  first {dims} dimensions: recall@1 {np.mean(np.argmax(q @ d.T, axis=1) == gold):.2f}")

# A cross-encoder reranks the top 10 with full attention between question and passage.
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", device="cpu")
top10 = np.argsort(-(fixed @ docs.T), axis=1)[:, :10]
start = time.perf_counter()
reranked = [top[reranker.rank(q, [PARAGRAPHS[i] for i in top])[0]["corpus_id"]]
            for q, top in zip(questions, top10)]
print(f"reranked top 10: recall@1 {np.mean(np.array(reranked) == gold):.2f} "
      f"({(time.perf_counter() - start) / len(questions) * 1000:.0f} ms per question)")
print("similarity of the first question to its gold paragraph:",
      float(model.similarity(fixed[:1], docs[gold[:1]])[0, 0]))
```

Output from our run:

```text
1,204 paragraphs embedded in 68 s; prompts defined by the model's config: {'query': '', 'document': ''}
recall@1 on 50 questions: encode_query as shipped 0.84, explicit prompt 0.80, encode_query after setting model.prompts 0.80
  first 384 dimensions: recall@1 0.80
  first 256 dimensions: recall@1 0.74
  first 128 dimensions: recall@1 0.70
reranked top 10: recall@1 0.90 (378 ms per question)
similarity of the first question to its gold paragraph: 0.6373019218444824
```

The result is not the one the listing was written to show, and that is the useful part.

- **The configuration defines empty prompts, so `encode_query` added nothing.** `model.prompts` is
  `{'query': '', 'document': ''}`: "as shipped" means no instruction at all. Code that calls
  `encode_query` because it "applies the query prompt" gets whatever the configuration says, and here
  that is nothing.
- **The recommended instruction did not help on this data.** Recall@1 was 0.84 without it and 0.80 with
  it, whether passed explicitly or set once in `model.prompts`. The two ways of applying it gave the same
  result, as they should. The gap is two questions out of 50, too few to call the instruction harmful.
  It is consistent with the model card, which says the v1.5 models were trained to retrieve well without
  the instruction and advises: "The best method to decide whether to add instructions for queries is
  choosing the setting that achieves better performance on your task." Other families depend on their
  prefixes far more. E5 models, for example, were trained with `query: ` and `passage: ` and their cards
  warn of degraded performance without them. Read the card, check `model.prompts`, and measure both
  settings on your own questions.
- **Truncating an ordinary model cost a lot.** Keeping 256 of 384 dimensions lost six points of
  recall@1, and keeping 128 lost ten. bge-small was not trained with a Matryoshka objective, which
  matches the pattern measured in §5.3.
- **The reranker gained ten points for 378 ms per question.** Scoring ten candidates with a cross-encoder
  on a CPU raised recall@1 from 0.80 to 0.90. Whether that latency is affordable depends on the
  product (§5.6 and §6.11).

The last line shows `similarity` returning a cosine score, 0.64, for normalized vectors. The model's
configured similarity function is cosine, so this is the same number a dot product would give.

### Practices

- **Check the model's prompts.** `model.prompts` shows what `encode_query` and `encode_document` will
  prepend. If a model card asks for an instruction and the configuration does not define it, set
  `model.prompts` once at startup rather than passing `prompt=` at every call site.
- **Normalize, and use one similarity everywhere.** With `normalize_embeddings=True`, dot product and
  cosine agree (§5.2); make the vector store use the same metric.
- **Batch and cache.** Encode documents in batches at ingestion and cache the vectors by model and
  content hash (§6.7); encode queries one at a time at request time, where latency, not throughput,
  matters.
- **Keep the model name and revision with the vectors.** Vectors from different models, or different
  revisions of one model, are not comparable (§6.7 measured the damage).

> **Key takeaways**
> - `encode_query` applies whatever prompt the model's configuration defines, and for bge-small that was
>   nothing. Check `model.prompts` and the model card.
> - The recommended bge instruction did not help on this data (recall@1 0.84 without, 0.80 with); other
>   families, such as E5, need their prefixes. Measure both settings.
> - Truncating a model not trained for it (no Matryoshka objective) cost 6 points of recall@1 at 256
>   dimensions and 10 at 128.
> - A cross-encoder reranker added 10 points of recall@1 (0.80 to 0.90) for 378 ms per question on a CPU.

---

## 7.14 The Same App, Five Ways

> **In plain words.** This section builds the same small RAG application six ways (the plain SDK,
> LangChain, LlamaIndex, Haystack and Pydantic AI in two modes), with the same retriever, prompt, model
> and questions, and records every request each one sends. It is the chapter's experiment: what changes
> when only the framework changes?

Framework comparisons usually compare feature lists. This one compares behavior and cost, by building
one small application five times with the same model, the same retriever and the same prompt, and
measuring what differs. The application answers a question from the SQuAD corpus of Chapter 6: retrieve
three paragraphs with BM25, ask the model for a short answer and the numbers of the passages that contain
it, and return a validated Pydantic object.

### The shared parts

Everything that is not the framework's job lives in one module, so that each implementation contains
only the framework code:

```python
"""kb.py — the shared pieces of Chapter 7's apps: corpus, BM25 search, answer schema, prompt, scoring."""
import json
import re
import string
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from bm25 import BM25                                   # Chapter 5, §5.4

KB = json.loads((Path(__file__).parent / "kb.json").read_text(encoding="utf-8"))
PARAGRAPHS, QUESTIONS = [p["text"] for p in KB["paragraphs"]], KB["questions"]
_index = BM25(PARAGRAPHS)

SYSTEM = ("Answer the question using only the numbered passages. Reply with a short answer of a few words "
          "and the numbers of the passages that contain it.")


class Answer(BaseModel):
    answer: str = Field(description="A short answer of a few words.")
    sources: list[int] = Field(description="Numbers of the passages that contain the answer.")


def search(question: str, k: int = 3) -> list[str]:
    """The k best paragraphs by BM25: every app in this chapter retrieves through this one function."""
    return [PARAGRAPHS[i] for i in np.argsort(-_index.scores(question), kind="stable")[:k]]


def user_message(question: str, passages: list[str]) -> str:
    context = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    return f"Passages:\n{context}\n\nQuestion: {question}"


def normalize(text: str) -> str:
    """SQuAD's normalization (Chapter 6): lowercase, no punctuation or articles, single spaces."""
    text = "".join(ch for ch in text.lower() if ch not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def is_correct(prediction: str, answers: list[str]) -> bool:
    return any(f" {normalize(a)} " in f" {normalize(prediction)} " for a in answers)
```

`kb.json` holds the 1,204 SQuAD paragraphs and the first 50 answerable questions of Chapter 6's sample.

### Five implementations

The reference uses the OpenAI SDK alone:

```python
"""app_plain.py — the reference implementation: the OpenAI SDK, a Pydantic model and nothing else."""
import os

from openai import OpenAI

from kb import SYSTEM, Answer, search, user_message

client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8001/v1"),
                api_key=os.environ.get("OPENAI_API_KEY", "local"), timeout=60, max_retries=2)
MODEL = os.environ.get("MODEL", "qwen2.5-0.5b-instruct")


def answer(question: str) -> Answer:
    completion = client.chat.completions.parse(
        model=MODEL, max_tokens=150,                    # bound every call's output
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": user_message(question, search(question))}],
        response_format=Answer)                         # JSON schema derived from the Pydantic model
    return completion.choices[0].message.parsed         # validated Answer, or an exception
```

LangChain, as a chain of a retrieval step, a prompt template and structured output:

```python
"""app_langchain.py — the same app as an LCEL chain: retrieve, fill a prompt template, typed output."""
import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

from kb import SYSTEM, Answer, search, user_message

llm = ChatOpenAI(model=os.environ.get("MODEL", "qwen2.5-0.5b-instruct"),
                 base_url=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8001/v1"),
                 api_key=os.environ.get("OPENAI_API_KEY", "local"), timeout=60, max_retries=2,
                 max_tokens=150)
prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", "{message}")])
chain = (RunnablePassthrough.assign(message=lambda x: user_message(x["question"], search(x["question"])))
         | prompt
         | llm.with_structured_output(Answer))          # default method for ChatOpenAI: a JSON schema


def answer(question: str) -> Answer:
    return chain.invoke({"question": question})
```

LlamaIndex, as a query engine over a custom retriever, with our prompt and a typed output:

```python
"""app_llamaindex.py — the same app as a LlamaIndex query engine over a custom retriever, typed output."""
import os

from llama_index.core import ChatPromptTemplate
from llama_index.core.llms import ChatMessage
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.llms.openai_like import OpenAILike

from kb import SYSTEM, Answer, search


class KBRetriever(BaseRetriever):
    """Any search function becomes a retriever: return nodes, here numbered for citation."""

    def _retrieve(self, query_bundle):
        return [NodeWithScore(node=TextNode(text=f"[{i}] {p}"), score=1.0)
                for i, p in enumerate(search(query_bundle.query_str), 1)]


llm = OpenAILike(model=os.environ.get("MODEL", "qwen2.5-0.5b-instruct"),
                 api_base=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8001/v1"),
                 api_key=os.environ.get("OPENAI_API_KEY", "local"), timeout=60, max_retries=2,
                 is_chat_model=True, is_function_calling_model=True, context_window=32768,
                 max_tokens=150)
qa_template = ChatPromptTemplate([
    ChatMessage(role="system", content=SYSTEM),
    ChatMessage(role="user", content="Passages:\n{context_str}\n\nQuestion: {query_str}")])
engine = RetrieverQueryEngine.from_args(KBRetriever(), llm=llm, text_qa_template=qa_template,
                                        output_cls=Answer)


def answer(question: str) -> Answer:
    return engine.query(question).response              # with output_cls, the response is an Answer
```

Haystack, as a pipeline of a custom component, a prompt builder and a generator:

```python
"""app_haystack.py — the same app as a Haystack pipeline: a retriever component, a prompt, a generator."""
import os

from haystack import Pipeline, component
from haystack.components.builders import ChatPromptBuilder
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret

from kb import SYSTEM, Answer, search


@component
class KBRetriever:
    """Wrap any search function as a component: declare the outputs, return them as a dict."""

    @component.output_types(passages=list[str])
    def run(self, question: str):
        return {"passages": search(question)}


os.environ.setdefault("OPENAI_API_KEY", "local")     # Haystack reads secrets from the environment only
template = [ChatMessage.from_system(SYSTEM),
            ChatMessage.from_user("Passages:\n"
                                  "{% for p in passages %}[{{ loop.index }}] {{ p }}\n\n{% endfor %}"
                                  "Question: {{ question }}")]
pipeline = Pipeline()
pipeline.add_component("retriever", KBRetriever())
pipeline.add_component("prompt", ChatPromptBuilder(template=template,
                                                   required_variables=["passages", "question"]))
pipeline.add_component("llm", OpenAIChatGenerator(
    api_key=Secret.from_env_var("OPENAI_API_KEY"),     # a token secret would block serialization
    model=os.environ.get("MODEL", "qwen2.5-0.5b-instruct"),
    api_base_url=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8001/v1"),
    generation_kwargs={"response_format": Answer, "max_tokens": 150}, timeout=60,
    max_retries=2))
pipeline.connect("retriever.passages", "prompt.passages")
pipeline.connect("prompt.prompt", "llm.messages")


def answer(question: str) -> Answer:
    result = pipeline.run({"retriever": {"question": question}, "prompt": {"question": question}})
    return Answer.model_validate_json(result["llm"]["replies"][0].text)
```

Pydantic AI, as an agent with a typed output, first with its default output mode and then asking for the
provider's native JSON-schema output:

```python
"""app_pydantic_ai.py — the same app as a Pydantic AI agent, typed output (by default an output tool)."""
import os

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from kb import SYSTEM, Answer, search, user_message

provider = OpenAIProvider(base_url=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8001/v1"),
                          api_key=os.environ.get("OPENAI_API_KEY", "local"))
model = OpenAIChatModel(os.environ.get("MODEL", "qwen2.5-0.5b-instruct"), provider=provider)
agent = Agent(model, output_type=Answer, instructions=SYSTEM, model_settings={"max_tokens": 150})


def answer(question: str) -> Answer:
    return agent.run_sync(user_message(question, search(question))).output
```

```python
"""app_pydantic_ai_native.py — Pydantic AI again, asking for the provider's native JSON-schema output."""
from pydantic_ai import Agent, NativeOutput

from app_pydantic_ai import model
from kb import SYSTEM, Answer, search, user_message

agent = Agent(model, output_type=NativeOutput(Answer), instructions=SYSTEM,
              model_settings={"max_tokens": 150})


def answer(question: str) -> Answer:
    return agent.run_sync(user_message(question, search(question))).output
```

Each implementation uses its framework's idiomatic way of getting a typed result, which is the point:
in each case the framework, not our code, decides how the request for structure reaches the model.

### The measurement

The harness runs each implementation in a fresh interpreter (so that import time is measured cold in the
process, warm on disk), answers the 50 questions, and reads the server's request log to count requests
and prompt tokens per question. It also counts the installed packages each framework pulls in beyond
those the shared module needs, and the lines of code of each implementation, without comments and
docstrings.

```python
"""five_ways.py — the same app in five frameworks: answers, requests, tokens, import time, dependencies,
code size.

Start the server first:  REQUEST_LOG=requests.jsonl uvicorn openai_local:app --port 8001
"""
import ast
import json
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

import kb

APPS = {  # implementation: the distributions it needs beyond kb.py
    "app_plain": ["openai"],
    "app_langchain": ["langchain-openai"],
    "app_llamaindex": ["llama-index-core", "llama-index-llms-openai-like"],
    "app_haystack": ["haystack-ai"],
    "app_pydantic_ai": ["pydantic-ai-slim[openai]"],
    "app_pydantic_ai_native": ["pydantic-ai-slim[openai]"],
}
LOG = Path("requests.jsonl")


def closure(roots: list[str]) -> dict[str, int]:
    """Every installed distribution the roots pull in, with its size on disk in bytes."""
    seen, sizes, todo = set(), {}, [Requirement(r) for r in roots]
    while todo:
        req = todo.pop()
        key = (canonicalize_name(req.name), frozenset(req.extras))
        if key in seen:
            continue
        seen.add(key)
        try:
            dist = distribution(req.name)
        except PackageNotFoundError:                    # optional dependency that is not installed
            continue
        sizes[key[0]] = sum(f.size or 0 for f in dist.files or [])
        for spec in dist.requires or []:
            dep = Requirement(spec)
            if dep.marker is None or any(dep.marker.evaluate({"extra": e}) for e in req.extras or {""}):
                todo.append(dep)
    return sizes


def code_lines(path: str) -> int:
    """Lines of code: no blank lines, comments or docstrings."""
    source = Path(path).read_text(encoding="utf-8")
    docstrings = {n.body[0].lineno for n in ast.walk(ast.parse(source))
                  if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and n.body
                  and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    return sum(1 for i, line in enumerate(source.splitlines(), 1)
               if line.strip() and not line.strip().startswith("#") and i not in docstrings)


def run(app: str, *flags: str) -> dict:
    out = subprocess.run([sys.executable, "-W", "ignore", "run_app.py", app, *flags],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


gold_slot = [next((j for j, p in enumerate(kb.search(q["question"]), 1)
                   if p == kb.PARAGRAPHS[q["doc"]]), None) for q in kb.QUESTIONS]
base_deps = set(closure(["pydantic", "numpy", "nltk"]))   # what kb.py needs anyway
rows, first_requests, answers = [], {}, {}
for app, roots in APPS.items():
    import_s = min(run(app, "--import-only")["import_seconds"] for _ in range(3))
    before = LOG.read_text(encoding="utf-8").count("\n") if LOG.exists() else 0
    results = run(app)["results"]
    requests = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines()[before:]]
    first_requests[app] = requests[0]["body"] if requests else None
    answers[app] = [r.get("answer") for r in results]
    ok = [r for r in results if "error" not in r]
    deps = closure(roots)
    rows.append({
        "app": app,
        "correct": sum(kb.is_correct(r["answer"], q["answers"]) for r, q in zip(results, kb.QUESTIONS)
                       if "error" not in r),
        "cites gold": sum(s is not None and s in r.get("sources", []) for r, s in zip(results, gold_slot)),
        "errors": len(results) - len(ok),
        "requests": len(requests) / len(results),
        "prompt tokens": sum(r["prompt_tokens"] for r in requests) / len(results),
        "seconds": sum(r["seconds"] for r in results) / len(results),
        "import s": import_s,
        "dists": len(set(deps) - base_deps),
        "MB": sum(v for k, v in deps.items() if k not in base_deps) / 1e6,
        "lines": code_lines(f"{app}.py"),
    })

n = len(kb.QUESTIONS)
print(f"{n} SQuAD questions, BM25 top 3, {kb.__name__}.Answer as the output schema; "
      "same local model, greedy\n")
print(f"{'implementation':<24}{'correct':>8}{'cites':>7}{'errors':>7}{'req/q':>6}{'prompt tok':>11}"
      f"{'s/q':>6}{'import s':>9}{'+dists':>7}{'+MB':>6}{'lines':>6}")
for r in rows:
    print(f"{r['app']:<24}{r['correct']:>5}/{n}{r['cites gold']:>7}{r['errors']:>7}{r['requests']:>6.1f}"
          f"{r['prompt tokens']:>11.0f}{r['seconds']:>6.2f}{r['import s']:>9.2f}{r['dists']:>7}"
          f"{r['MB']:>6.0f}{r['lines']:>6}")
for app in APPS:
    same = sum(a == b for a, b in zip(answers[app], answers["app_plain"]))
    print(f"  {app}: same answer as app_plain for {same} of {n} questions")
Path("five_ways_requests.json").write_text(json.dumps(first_requests, indent=2), encoding="utf-8")
```

Output from our run:

```text
50 SQuAD questions, BM25 top 3, kb.Answer as the output schema; same local model, greedy

implementation           correct  cites errors req/q prompt tok   s/q import s +dists   +MB lines
app_plain                  33/50     42      1   1.0        576  6.38     0.75      9    12    13
app_langchain              33/50     42      1   1.0        576  6.26     2.01     32    30    15
app_llamaindex             25/50     41      0   1.0        787  7.75     2.26     56    85    24
app_haystack               33/50     42      1   1.0        576  6.33     3.74     35    33    32
app_pydantic_ai            29/50     40      0   1.0        766  7.59     1.69     20    32    11
app_pydantic_ai_native     33/50     42      1   1.0        576  6.09     1.73     20    32     7
  app_plain: same answer as app_plain for 50 of 50 questions
  app_langchain: same answer as app_plain for 50 of 50 questions
  app_llamaindex: same answer as app_plain for 29 of 50 questions
  app_haystack: same answer as app_plain for 50 of 50 questions
  app_pydantic_ai: same answer as app_plain for 29 of 50 questions
  app_pydantic_ai_native: same answer as app_plain for 50 of 50 questions
```

- **Where the request was the same, so was the result.** The plain SDK, LangChain, Haystack and Pydantic
  AI with native output sent the same two messages and the same JSON schema in `response_format`, and gave
  the same answer to all 50 questions: 33 correct, the gold passage cited 42 times, and the same one
  failure, since an identical request under greedy decoding fails identically. With the request held
  fixed, the framework made no difference to quality, and every question took between 6.1 and 6.4 seconds.
- **Where the framework changed the request, it changed the answers.** LlamaIndex and Pydantic AI's
  default mode asked for the answer as a call to a tool rather than as JSON output. The messages were
  identical, character for character, yet 21 of the 50 answers differed from the plain SDK's, and accuracy
  fell to 25 and 29 of 50. The model sees a different prompt: Qwen's chat template renders the tool
  definition into the system prompt, which added 211 and 190 tokens to every request (37% and 33% more
  input), and the model writes its answer inside a tool call, in the format it was trained on for tool
  use. Each question also took longer, 7.6 to 7.8 s. Neither mode is better in general; providers train
  tool calling heavily, and some models produce more accurate structured output through it. The point is
  that the choice changes behavior, and neither application chose it explicitly: Pydantic AI uses a tool
  by default, and LlamaIndex uses one whenever the model is declared as supporting function calling, as
  `is_function_calling_model=True` in `app_llamaindex.py` does.
- **The tool was described by a missing docstring.** Both frameworks use the output class's docstring as
  the tool's description, and `kb.Answer` has none, so LlamaIndex sent a description generated from the
  signature of an internal function ("`Answer(*args: Any, **kwargs: Any) -> ~Model` / Model function.")
  and Pydantic AI a generic one. A docstring on the output class is part of the prompt in tool mode. In
  Pydantic AI, choosing the output mode is one line, `NativeOutput(Answer)`, the whole difference between
  the last two rows.
- **Frameworks bring defaults you did not write.** LlamaIndex also sent `temperature: 0.1`, its default
  for OpenAI-compatible models, and `parallel_tool_calls: false`. This server decodes greedily and ignores
  the temperature; a hosted model would sample at 0.1, although the application never mentions a
  temperature.
- **The other costs are on the installation, not the request.** Importing the framework took 0.75 s for
  the plain SDK and up to 3.74 s for Haystack, measured as the best of three cold starts, which matters
  for serverless functions and command-line tools, and hardly for a long-running service. The packages
  installed beyond what `kb.py` needs ranged from 9 (12 MB) to 56 (85 MB) for LlamaIndex's two
  distributions: each is code to patch, audit and keep compatible (§11.16).
- **Lines of code are a weak signal at this size.** They range from 7 to 32, but the native Pydantic AI
  app imports its model from the first one, and Haystack's 32 include a component class around our
  retriever and the explicit wiring that makes the pipeline serializable (§7.9).

### What each framework sent

The recording server logged the body of every request, and `five_ways.py` saves the first request of each
implementation to `five_ways_requests.json`. All six sent the same two messages for every question. What
differed is how each asked for structure, and the parameters it added on its own:

| Implementation | Structure requested through | Parameters beyond the messages | Prompt tokens |
|----------------|-----------------------------|--------------------------------|--------------:|
| `app_plain` | `response_format`: JSON schema, strict | `max_tokens` | 576 |
| `app_langchain` | the same schema | `max_completion_tokens` | 576 |
| `app_llamaindex` | a tool named `Answer`, `tool_choice: "required"`, not strict | `max_tokens`, `temperature: 0.1`, `parallel_tool_calls: false` | 787 |
| `app_haystack` | the same schema | `max_tokens`, `n: 1` | 576 |
| `app_pydantic_ai` | a tool named `final_result`, `tool_choice: "required"`, strict | `max_completion_tokens` | 766 |
| `app_pydantic_ai_native` | the schema without `title` keys, strict | `max_completion_tokens` | 576 |

*Prompt tokens are the average per request, counted by the server after applying the chat template.*

Three details are worth noticing. LangChain and Pydantic AI translate our `max_tokens` setting into
OpenAI's newer `max_completion_tokens` parameter, which OpenAI's reasoning models require; check that
an OpenAI-compatible server honours it before relying on it as a cost bound (this one accepts both). The
four schema requests differ only in the `title` keys, which Pydantic AI leaves out and which do not
constrain the output, so the four produced identical prompts and identical answers. And this is the tool
definition LlamaIndex sent with every question:

```json
{
  "type": "function",
  "function": {
    "name": "Answer",
    "description": "Answer(*args: Any, **kwargs: Any) -> ~Model\nModel function.",
    "parameters": {
      "properties": {
        "answer": {"description": "A short answer of a few words.", "title": "Answer", "type": "string"},
        "sources": {"description": "Numbers of the passages that contain the answer.",
                    "items": {"type": "integer"}, "title": "Sources", "type": "array"}
      },
      "required": ["answer", "sources"],
      "type": "object",
      "additionalProperties": false
    },
    "strict": false
  }
}
```

None of this is visible in the application code, and all of it reached the model. Reading the requests
explained the differences in the results table.

### What the numbers do not say

Lines of code and import times measure a toy; in a real application the framework code is a small part
of the whole, and a framework's integrations can save far more code than this benchmark could show. What
carries over is the method: **run your candidate frameworks against a recording server, read the requests
they send, and evaluate the answers on your own questions** before you commit. A framework that changes
the prompt, adds a request or forces a tool call changes quality, latency and cost, and none of that is
visible in its documentation's quickstart.

> **Key takeaways**
> - **Where the request was the same, so was the result**: four implementations sent identical messages
>   and schemas and all scored 33 of 50, with identical answers.
> - **Where a framework changed the request, it changed the answers**: LlamaIndex and Pydantic AI's
>   default asked for the answer through a tool call, which added 190–211 prompt tokens and dropped
>   accuracy to 25 and 29 of 50.
> - Frameworks add defaults you never wrote (a temperature of 0.1, a tool description generated from an
>   internal function). Reading the recorded requests explained every difference.
> - Other costs sit in installation: import time from 0.75 s to 3.74 s and 9 to 56 extra packages to patch
>   and audit. Lines of code are a weak signal at this size.

---

## 7.15 Production Patterns and Anti-Patterns

> **In plain words.** Whichever framework you choose, the same habits keep it from hurting you: own the
> core, put choices in configuration, retry in one place, make every request visible, test in layers, and
> upgrade deliberately. This section collects those patterns and the anti-patterns that cause most
> production pain.

Whatever library sends your requests, the same engineering applies. This section collects the patterns
that keep framework code maintainable, testable and observable.

### Patterns

- **A thin core you own.** Business rules, prompts, schemas, retrieval and tool implementations live in
  plain modules with no framework imports (`kb.py` in §7.14). Frameworks call into them. Switching or
  upgrading a framework then touches the glue, not the logic.
- **Configuration, not code, selects models.** Model names, base URLs, timeouts, retry counts and token
  limits come from configuration (environment variables or a settings object, §11.15), so that a staging
  environment can use a local model and production a hosted one with the same code.
- **One owner for retries and timeouts.** The SDK retries; a framework may retry; a gateway may retry; your
  task queue may retry. Decide which layer owns retries for each failure class and turn the others off,
  or a single rate limit multiplies into dozens of requests (§11.12).
- **Make the request visible.** Log or trace the final request and response of every model call, with
  its model, token counts and latency, in a form you can search (LangSmith, Logfire, Langfuse, Phoenix or
  an OpenTelemetry backend, §11.18). The recording server of §7.2 is the development-time version of the
  same idea.
- **Test in three layers.** Unit tests with a fake model (LangChain's fake chat models, Pydantic AI's
  `TestModel`, a mock transport for the SDKs, as in §7.3 and §7.4) check your code paths in milliseconds;
  a small set of live smoke tests checks that each provider integration still works; an evaluation set
  checks quality on every change of prompt, model, framework or version (§12.9).
- **Pin, lock and upgrade deliberately.** Pin exact versions in a lock file, upgrade on a schedule, read
  the changelogs of the framework and its integration packages, and run the evaluation set before and
  after. Upgrades of these libraries change behavior, not just APIs.
- **Escape hatches.** Before adopting a framework, find out how to get at the raw request and response,
  how to pass a provider-specific parameter, and how to replace a component with your own. If any of the
  three is hard, the framework will eventually be in your way.

### Anti-patterns

| Anti-pattern | Why it hurts | Instead |
|---|---|---|
| A framework for a single LLM call | Dependencies, indirection and upgrades for nothing | The provider SDK and a Pydantic model |
| Business logic inside framework classes | Locked to one framework and version | Plain functions and classes, wrapped by the framework |
| Defaults left unread (prompts, chunking, output modes) | Behavior you did not choose, changing with versions | Print and set them; check the requests (§7.14) |
| Stacked abstractions (a framework calling a gateway calling another framework) | Three retry layers, three places to debug, mismatched features | One orchestration layer over one model-access layer |
| Untraced agents | Failures you cannot reproduce or explain | Tracing from the first prototype |
| Tutorials from an older major version | Deprecated APIs, removed behavior | The current documentation; check the version in every example |
| Framework types in your API contracts | Framework upgrades break clients | Your own Pydantic models at the boundaries |

> [!IMPORTANT]
> **Interview focus:** when asked how you would structure an LLM application, describe the layers (your
> core, orchestration, model access, models), say which libraries you would use for each and why, how you
> would test without calling a model, and how you would see every request in production. Mention one
> thing a framework did that surprised you and how you found out; interviewers value evidence that you
> look under the abstraction.

> **Key takeaways**
> - Keep a thin core you own (rules, prompts, schemas, retrieval, tools) and treat frameworks as
>   replaceable adapters.
> - Model names, URLs, timeouts and retry counts belong in configuration; one layer owns retries, because
>   retries at several layers multiply.
> - Log or trace the final request and response of every model call.
> - Test in three layers: unit tests with a fake model (milliseconds, every commit), a few live smoke
>   tests per provider integration, and an evaluation set run on every change of prompt, model, framework
>   or version.
> - Pin and lock versions, upgrade on a schedule with the evaluation set, and check for escape hatches
>   (raw request, custom parameters, replaceable components) before adopting a framework.

---

## Revision Sheet

**The mental model.** Your application talks to models through up to four layers: your own code, an
optional framework, an optional abstraction layer, and the provider's SDK and wire format. Only the wire
format is unavoidable. Each layer you add saves code and adds defaults, dependencies and a new place for
behavior to change. Keep business logic in your own modules, make every request visible, and let
evaluation, not taste, decide which layers earn their place.

**Decision rules.**

| If… | Then… | See |
|---|---|---|
| A few fixed LLM calls inside an existing service | Provider SDK + Pydantic models, no framework | §7.1 |
| Several providers, fallback, cost tracking | Your own thin layer, or LiteLLM | §7.4, §7.5 |
| Many document types and sources for RAG | LlamaIndex or Haystack for ingestion and retrieval | §7.8, §7.9 |
| An agent with tools, state, branching, human approval | LangGraph | §7.7, Ch. 9 |
| Typed agents in a FastAPI-style codebase | Pydantic AI | §7.10 |
| Steps are fixed and linear | A chain or plain functions, not a graph | §7.7 |
| Your code, not the model, should decide the control flow | A graph with a checkpointer | §7.7 |
| A local model in your process | Transformers with a pinned revision and left padding | §7.11 |

**Numbers worth remembering.**

- Same request, same answers: four implementations that sent the same messages and schema all scored 33 of
  50. The two that switched to tool-call output scored 25 and 29, with 33–37% more input tokens (§7.14).
- A connection to a dead endpoint cost 7.4 s through the SDK's default retries with a 2-second timeout
  (§7.2); a router's fallback took 10.5 s, mostly on the dead primary (§7.5).
- Right padding broke 7 of 8 batched answers with no exception; batching tripled CPU throughput (§7.11).
- A random split of SQuAD leaked all 35 test articles into the dev split (§7.12).
- A cross-encoder reranker added 10 points of recall@1 for 378 ms per question on a CPU (§7.13).

**The mistakes that cost the most.**

1. Not reading what the framework sends: default prompts, temperatures and tool modes reach the model
   whether you wrote them or not (§7.8, §7.14).
2. Retries at several layers at once (SDK, framework, gateway, your code), which multiply (§7.15).
3. Example values in tool descriptions that collide with real data (§7.2).
4. Trusting a schema to guarantee meaning: it guarantees shape. Use `Literal` types and validation (§7.2).
5. Unpinned models, datasets and framework versions, and upgrades without an evaluation run (§7.11, §7.15).
6. Loading serialized pipelines or checkpoints from untrusted sources (§7.7, §7.9).

**Test yourself.**

1. Your team wants LangChain for a service that makes two fixed LLM calls. What do you recommend, and
   what would change your mind? (§7.1)
2. Name the four parts of a provider-agnostic layer. (§7.4)
3. Two frameworks give different accuracy with the same model and prompt. How do you find out why? (§7.14)
4. When is a LangGraph graph better than an agent, and better than a chain? (§7.7)
5. Why must left padding be used for batched generation with a decoder-only model? (§7.11)

---

## 7.16 Hands-On Labs

All labs run on a laptop CPU against the local server of §7.2, unless marked otherwise.

### Lab 7.1 — Read what your framework sends (60–90 minutes)

**Goal:** know exactly what reaches the model when you use a framework.

1. Start `openai_local.py` with `REQUEST_LOG` set. Pick the framework your team uses (or the one you are
   most likely to use) and write the simplest structured-output call in it.
2. Diff its request against the plain SDK request for the same task: messages, extra system text, tools,
   `tool_choice`, `response_format`, sampling parameters, number of requests.
3. Change one default (the structured-output method, a prompt template, a retry setting) and confirm the
   change in the log.

**Deliverable:** a one-page note listing every difference you found and the setting that controls it.

### Lab 7.2 — A provider layer with streaming (2 hours)

**Goal:** extend §7.4's layer with a feature it lacks.

1. Add `stream(system, messages) -> Iterator[str]` to the `ChatModel` protocol and implement it for both
   adapters (`chat.completions.create(stream=True)` and `messages.stream`).
2. Report time to first token and total time for the local adapter, and test the Anthropic adapter
   against a mock transport that returns server-sent events (§7.3's test shows the event format).
3. Make `Fallback` fail over only if the primary fails *before* the first token, and explain why failing
   over mid-stream is harder.

**Deliverable:** the code, tests that pass without network access, and the timings.

### Lab 7.3 — Same app, your framework, your data (2–3 hours)

**Goal:** repeat §7.14 where it matters to you.

1. Replace `kb.json` with 200 to 500 of your own documents and 30 to 50 questions with known answers.
2. Implement the app with the plain SDK and with the framework you are considering. Keep the retrieval
   and the prompt identical.
3. Run `five_ways.py` with both. Compare answers, requests, tokens, import time and dependencies, and
   read the first request of each.

**Deliverable:** a decision record (one page): which you would ship, why, and what you would configure
differently from the framework's defaults.

### Lab 7.4 — A checked RAG graph with human review (90 minutes)

**Goal:** use LangGraph's checkpointer for something a chain cannot do.

1. Extend `lg_rag.py`: when the second attempt still fails the grounding check, route to a `review`
   node that calls `interrupt()` (from `langgraph.types`) with the question, passages and draft answer.
2. Resume the paused thread with `Command(resume=...)` carrying a reviewer's corrected answer, and
   confirm that the final state contains it.
3. Restart the Python process between the interrupt and the resume, using a SQLite or Postgres
   checkpointer instead of `InMemorySaver`, and show that the thread survives.

**Deliverable:** the graph, a transcript of one paused-and-resumed run, and a note on what in your nodes
must be idempotent.

### Lab 7.5 — An evaluation set with Datasets (60 minutes)

**Goal:** build an evaluation set that does not leak.

1. From SQuAD 2.0's validation split, build a dev/test split **by article** (all questions of an article
   on one side) with `Dataset.filter` and a fixed list of test titles.
2. Add columns for source, version and question type (answerable or not), and export the test split to
   Parquet.
3. Re-run §7.13's retrieval comparison on dev and on test, and report both.

**Deliverable:** the script, the Parquet file's schema and row counts, and the two results.

### Lab 7.6 — Framework upgrade drill (optional; 60 minutes)

**Goal:** practice the upgrade procedure of §7.15 before you need it.

1. In a fresh virtual environment, install the previous minor version of your chosen framework and its
   integration package, and run your Lab 7.3 implementation and its evaluation.
2. Upgrade to the current version, read the changelog entries in between, run again, and diff the
   recorded requests and the answers.

**Deliverable:** a list of behavior changes (not just API changes) between the two versions, and whether
your evaluation caught them.

---

## 7.17 Knowledge Checkpoint

Answer each question before expanding the solution.

<details>
<summary><strong>1.</strong> Name the four layers of the GenAI Python ecosystem in Figure 7.1. Which layers can an application skip?</summary>

From the bottom up, the layers are model libraries (Transformers, Datasets, Sentence Transformers),
provider SDKs and their wire formats, abstraction layers (LiteLLM or your own provider layer), and
frameworks (LangChain, LangGraph, LlamaIndex, Haystack, Pydantic AI). The abstraction layers and
frameworks are optional. Every request still ends as an HTTP call to a model server or a function call
into a local model. An application can call an SDK directly, so the design question is how many layers
it needs (§7.1).
</details>

<details>
<summary><strong>2.</strong> Why does the OpenAI Chat Completions format matter even to teams that never call OpenAI?</summary>

It is the format that most serving engines speak: vLLM, Ollama, llama.cpp's server, LM Studio and Text
Generation Inference. Hosted open-model providers and most gateways accept it too. The `openai` client
and every framework's OpenAI integration therefore work against all of these servers once you change
`base_url` and `api_key`. That is how this chapter ran five frameworks against one local model (§7.2).
</details>

<details>
<summary><strong>3.</strong> What does the OpenAI SDK do by default when a request fails, and which two settings should a service change or check?</summary>

It retries twice, with exponential backoff from 0.5 s up to 8 s, on:

- connection errors and timeouts;
- 408, 409 and 429 responses;
- 5xx responses.

It honors `retry-after`, and it does not retry when that header asks for more than two minutes. The
default timeout is ten minutes. A service should set a timeout that fits its latency budget. It should
also make sure no other layer retries the same failures, or the attempts multiply (§7.2, §7.15). The
Anthropic SDK has the same defaults (§7.3).
</details>

<details>
<summary><strong>4.</strong> List four ways a Messages API request differs from a Chat Completions request.</summary>

1. The system prompt is a separate parameter, not a message.
2. `max_tokens` is required.
3. Content is a list of typed blocks (`text`, `tool_use`, `tool_result`, `thinking`, ...), not a string.
4. Tool results go back as `tool_result` blocks in a `user` message, with all results of one turn in one
   message.

Two more points for current models: sampling parameters such as `temperature` are rejected, and thinking
blocks must be sent back unchanged when a tool loop continues (§7.3).
</details>

<details>
<summary><strong>5.</strong> Code that reads <code>response.content[0].text</code> worked for months, then started failing. What changed, and what is the fix?</summary>

With adaptive thinking, or when the model calls a tool, the first content block can be a `thinking` or
`tool_use` block, and neither has `.text`. Filter blocks by `type` and join the text blocks. Check
`stop_reason` too (`end_turn`, `max_tokens`, `tool_use`, `refusal`) before you use the content (§7.3).
</details>

<details>
<summary><strong>6.</strong> In the provider layer of §7.4, why does <code>Fallback</code> fail over on some errors but not on others?</summary>

It fails over only on errors that another provider might not have: outages, rate limits, timeouts and
connection failures. A 400 for an invalid request is a bug in the request, and it would fail on every
provider. Failing over would only hide it and add latency, so the error propagates immediately (§7.4).
</details>

<details>
<summary><strong>7.</strong> What does a thin provider layer need, and when is LiteLLM the better choice?</summary>

It needs four things:

- a neutral message format;
- one adapter per wire format that translates requests and normalizes replies and usage;
- a tool registry that each adapter renders;
- policies (fallback, routing, budgets, logging) written against the common interface.

LiteLLM is the better choice when you need many providers or switch often, or when you need a shared
gateway with keys, budgets and logs for several teams. It also fits when you want cost tracking from a
maintained price table. Keep the provider SDK for features that the translation does not cover, such as
citations or server-side threads (§7.4, §7.5).
</details>

<details>
<summary><strong>8.</strong> What does the <code>method</code> argument of LangChain's <code>with_structured_output</code> decide, and why set it explicitly?</summary>

It decides how the structured object is requested:

- `"json_schema"` uses the provider's native structured output; it is the default for `ChatOpenAI`.
- `"function_calling"` forces a tool call whose arguments are the object.
- `"json_mode"` asks for JSON without a schema, with instructions in the prompt.

A provider or local server may support one method and not another, and each method changes what the
model sees. Leaving the choice to a default means a framework upgrade or a model change can change your
requests silently (§7.6, §7.14).
</details>

<details>
<summary><strong>9.</strong> What is middleware in LangChain's <code>create_agent</code>, and what would you use it for?</summary>

Middleware is a class whose hooks run in the agent loop:

- before or after each model call (`before_model`, `after_model`);
- around each model call (`wrap_model_call`);
- around each tool call (`wrap_tool_call`).

Use it for concerns that every agent needs, written once:

- call and tool limits;
- retries and model fallback;
- summarizing long conversations;
- PII redaction and human approval of tool calls;
- logging and policy checks (§7.6).
</details>

<details>
<summary><strong>10.</strong> You must choose between a chain, an agent and a LangGraph graph. What decides it?</summary>

Who controls the flow decides it:

- **Fixed linear steps:** use a chain.
- **The model chooses tools and when to stop, and a wrong choice is acceptable:** use an agent.
- **Your code decides branches and loops:** use a graph. This covers verification loops, approvals that
  pause and resume, parallel steps that join, and explicit hand-offs.

The checkpointer often decides it, because it gives memory per thread, resumption after failures and
human-in-the-loop interrupts. Nodes can run again on resume, so their side effects must be idempotent
(§7.7).
</details>

<details>
<summary><strong>11.</strong> How do you use LlamaIndex's response synthesis with a retriever you already have, and what happens if <code>OpenAILike</code> is not told the model supports function calling?</summary>

Subclass `BaseRetriever` and implement `_retrieve` so that it returns nodes with scores. Query engines,
postprocessors and synthesizers then work unchanged. If neither `is_function_calling_model` nor
`should_use_structured_outputs` is set, structured output (`output_cls`) uses neither a forced tool call
nor a JSON-schema `response_format`. LlamaIndex falls back to a text-completion program that adds JSON
format instructions to the prompt and parses the reply. That is less reliable, and the model receives a
different prompt (§7.8).
</details>

<details>
<summary><strong>12.</strong> What does Haystack's pipeline serialization give you, and why does <code>Secret.from_token</code> refuse to serialize?</summary>

A pipeline, with every component's settings, can be saved as YAML, reviewed and diffed in a pull request,
and loaded in tests and in production. `Secret.from_token` holds the key itself, and writing it to a file
would leak it. `Secret.from_env_var("OPENAI_API_KEY")` serializes as a reference to the variable instead,
so use it for anything you serialize (§7.9).
</details>

<details>
<summary><strong>13.</strong> In Pydantic AI, why should a tool read the current customer from <code>RunContext</code> rather than from an argument?</summary>

The model chooses the arguments, so a prompt injection or a confused model can supply another
customer's ID. The dependencies come from the authenticated session in your code. A tool that filters by
`ctx.deps.customer_id` cannot return another customer's data, whatever the model asks for. Authorization
belongs in code and dependencies, not in the prompt (§7.10, §9.16).
</details>

<details>
<summary><strong>14.</strong> Give three practices for running a Transformers model inside a service.</summary>

Any three of these:

- Pin `revision=` to a commit hash, so that a repository update cannot change your model or tokenizer
  silently.
- Choose dtype and device on purpose; float32 is usually fastest on a CPU.
- Pad on the left for batched generation with decoder-only models.
- Load the model once at startup, not per request.
- Pass `do_sample=False` where outputs must be repeatable.
- Never enable `trust_remote_code` without reading and pinning the code it runs (§7.11).
</details>

<details>
<summary><strong>15.</strong> Why is a random split of SQuAD questions a poor evaluation split, and what should you split by?</summary>

Questions about the same article land on both sides, so a system tuned on the dev split has in effect
seen the test articles, and test scores overestimate performance on new documents. Split by the unit that
production traffic will not share with the test set: article, document, customer or time. Then freeze and
version the test split (§7.12).
</details>

<details>
<summary><strong>16.</strong> <code>encode_query</code> is called, yet a bge model retrieves worse than its model card suggests. What is the likely cause, and how do you fix it once?</summary>

`encode_query` applies only the prompts defined in the model's Sentence Transformers configuration. If
the configuration defines no query prompt, the model card's instruction is never added. Check
`model.prompts`, and set the query prompt once at startup instead of passing `prompt=` at every call
site. Make sure indexing and querying use the same model and revision (§7.13).
</details>

<details>
<summary><strong>17.</strong> How do you find out what a framework actually sends to the model?</summary>

Record the requests:

- with a recording server, as in §7.2, or a logging proxy;
- with the framework's tracing (LangSmith, Logfire, OpenTelemetry);
- by printing its prompts, for example with `get_prompts()` in LlamaIndex.

Compare the result with the plain-SDK request for the same task. Check the messages, any extra system
text, the tools, `tool_choice`, `response_format`, the sampling parameters and the number of requests
(§7.14, Lab 7.1).
</details>

---

## 7.18 Interview Questions

These are representative questions of the kind asked in GenAI engineering interviews, with model
answers. The full question bank is in [Interview Preparation](Interview_Preparation/README.md).

**Q1. When would you use a framework like LangChain or LlamaIndex, and when would you use the provider
SDK directly?** *(Medium)*
Use the SDK when the application makes a few model calls in a fixed order, uses one or two providers and
has its own retrieval: the code stays short, every request is visible, and there is no upgrade churn. Use
a framework when its integrations replace code you would otherwise write (many loaders, vector stores,
tracing), when you build agents with tools, state and approvals (LangGraph's persistence and interrupts),
or when a team needs shared conventions. Either way, keep business logic in plain modules and make the
final request visible through tracing (§7.1, §7.15).
*Follow-up:* What would make you remove a framework from a project? (Debugging time spent inside its
abstractions, defaults that fight your requirements, upgrades that keep breaking, or a dependency tree
that hurts cold starts.)

**Q2. What hidden behaviors can a framework introduce, and how do you find them?** *(Medium)*
Extra prompt text (format instructions, default system prompts), a different structured-output method
(a forced tool call instead of a JSON schema), extra requests (retries, refinement passes, validation
retries), default sampling parameters, truncation and chunking defaults. Find them by recording the
requests at a proxy or a local server, by tracing, and by printing the framework's prompts (for example
`get_prompts()` in LlamaIndex). §7.14 recorded such differences for one task.

**Q3. How does an OpenAI-compatible server implement guaranteed JSON output or a forced tool call?**
*(Hard)*
With constrained decoding: at each step the server masks the logits of every token that would make the
output violate the JSON schema, so the model can only produce valid output (§4.5). A forced tool call is
the same mechanism with a schema that allows only calls to the permitted tools. With `tool_choice="auto"`,
the model writes the call as text (for Qwen, inside `<tool_call>` tags) and the server parses it, which
can fail; that is why strict or forced modes exist.
*Follow-up:* What does constrained decoding not guarantee? (That the content is correct: a valid JSON
object can contain a wrong answer.)

**Q4. Design a provider-agnostic LLM layer for a company that uses two providers and a local model.**
*(Hard)*
A neutral message and tool format owned by the application; one adapter per wire format (Chat
Completions, Messages, Responses) that translates requests and normalizes replies and usage; a tool
registry rendered by each adapter; and policies that wrap any model: fallback on retryable errors only,
routing by task or cost, budgets, logging. Test each adapter against mock transports and run live smoke
tests per provider. Keep provider-only features (citations, server-side state) in code that knows the
provider. Consider LiteLLM or a gateway once providers or teams multiply (§7.4, §7.5).
*Follow-up:* What is hard about fallback during streaming? (Tokens already sent to the user cannot be
taken back; fail over only before the first token, or restart the answer visibly.)

**Q5. Your RAG service retries failed model calls, and an outage at the provider turned into a tenfold
spike in requests. What happened?** *(Medium)*
Retries were stacked: the SDK retries twice by default, the framework or gateway retried again, and the
task queue retried the whole job, so every user request became many provider requests, which also hit
rate limits. Give one layer ownership of retries per failure class, use exponential backoff with jitter
and the provider's `retry-after`, cap total attempts, and add a circuit breaker that fails fast during an
outage (§7.15, §11.12).

**Q6. What does LangGraph give you that a LangChain chain or a simple agent loop does not?** *(Medium)*
Explicit control flow over typed state (branches and loops decided by your code), checkpointing after
every step (memory per thread, resumption after crashes, inspection of past states), human-in-the-loop
interrupts that can pause a workflow for days, and streaming of intermediate updates. Use it when the
workflow has verification loops, approvals or long-running steps; use a chain for fixed linear steps and
an agent when the model should choose the steps (§7.7).
*Follow-up:* What must be true of a node's side effects? (Idempotent: a node can run again from its start
on resume.)

**Q7. How do you test code that calls an LLM through a framework?** *(Medium)*
Three layers. Unit tests replace the model with a fake (LangChain's fake chat models, Pydantic AI's
`TestModel` or `FunctionModel`, a mock HTTP transport for SDKs) and check control flow, parsing, error
handling and the exact requests sent. Live smoke tests call each real provider with one or two cheap
requests to catch API changes. An evaluation set measures quality on every change of model, prompt,
framework or version, with paired comparisons (§7.15, §12.9).

**Q8. What are the main differences between the OpenAI Chat Completions, OpenAI Responses and Anthropic
Messages APIs?** *(Medium)*
Chat Completions: a list of role messages, tool calls in the assistant message, results as `tool`
messages, stateless, and the de facto standard for open-source servers. Responses: instructions plus input
items, output items (messages, function calls, reasoning), results as `function_call_output` items, and
optional server-side state with `previous_response_id`. Messages: system as a separate parameter,
required `max_tokens`, typed content blocks, tool results as blocks in a user message, and thinking
blocks that must be returned verbatim (§7.2, §7.3, §4.6).

**Q9. How do you control cost and latency when using an LLM SDK in a service?** *(Medium)*
Set timeouts that match the latency budget; stream long answers; log usage per request and turn it into
cost; cache stable prompt prefixes (provider prompt caching) and repeated results; route simple requests
to cheaper models; batch offline work through batch APIs at a discount; and keep contexts short. Measure
each change against the evaluation set (§7.3, §11.6, §11.17).

**Q10. Why pin model and dataset revisions from the Hugging Face Hub?** *(Easy)*
A repository can change under the same name: new weights, a new tokenizer or chat template, a fixed or
broken file. Unpinned loads make deployments non-reproducible and can silently change outputs. Pin
`revision=` to a commit hash, keep a copy of the artifacts you serve, and treat an update as a change that
must pass evaluation (§7.11, §7.12).

**Q11. Batched generation with a decoder-only model returns garbage for some prompts in the batch. What is
the likely cause?** *(Easy)*
Right padding: shorter prompts end in padding tokens, and generation continues after them instead of after
the prompt. Use `padding_side="left"` for decoder-only generation, pass the attention mask, and set a
pad token (§7.11).

**Q12. An embedding-based search works in the notebook but recall drops in the service. Where do you
look?** *(Medium)*
At the query path: a missing query instruction or prompt (bge-style models need one, and `encode_query`
applies it only if the model's configuration defines it), a different model or revision at query time
than at indexing time, missing normalization or a different similarity metric in the vector store,
truncation of long inputs, and filters applied differently. Compare query vectors from the notebook and
the service for the same text (§7.13, §6.7).

**Q13. How would you evaluate whether moving an application from one framework to another is safe?**
*(Hard)*
Run both implementations against a recording server and diff the requests: prompts, output modes,
request counts, parameters. Then run both on the evaluation set with paired tests on accuracy and
faithfulness, plus latency and token cost per request, and inspect disagreements. Ship behind a flag with
shadow traffic if the change is large, and keep the business logic outside both so that the migration
touches only glue code (§7.14, §12.9).

---

## 7.19 Exercises

1. **Wire formats.** Write, by hand, the JSON request bodies for the same two-turn tool conversation
   (question, tool call, tool result, final answer) in Chat Completions, Responses and Messages format.
   Mark every field that has no equivalent in the other two.
2. **Retry arithmetic.** An SDK retries twice, a gateway retries three times, and a Celery task retries
   the whole job twice. During an outage, how many provider requests does one user request produce?
   Which layer would you keep, and with what backoff?
3. **The local server's limits.** List three features of the Chat Completions API that `openai_local.py`
   does not implement, and for each, a framework behavior that would break against it.
4. **Structured-output methods.** For `with_structured_output`, compare `json_schema`,
   `function_calling` and `json_mode` against the local server on ten questions: request shape, prompt
   tokens and validity of the output.
5. **Cost from usage.** Using the token counts logged in §7.14 for the plain implementation, compute the
   cost of a million requests on Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5 at the prices in §7.3, and the
   saving if the system prompt were cached at a tenth of the input price.
6. **Fallback policy.** Extend `Fallback` with a circuit breaker: after three consecutive failures of the
   primary, skip it for thirty seconds. Write a test with a fake model that fails on demand.
7. **Middleware.** Write a LangChain middleware that blocks a tool call whose arguments contain an order
   ID not owned by the current user (from the runtime context), returning an error message to the model.
8. **Graph or agent.** For each workflow, choose a chain, an agent or a graph, and justify: (a) translate
   a document and check its length; (b) answer support questions with five tools; (c) generate a contract
   draft that a lawyer approves before it is sent.
9. **Leaky splits.** Using `hf_datasets.py`, compare the share of test articles that also appear in dev
   for a random split and for a split by article. Explain what each would overestimate.
10. **Prompts and recall.** For `all-MiniLM-L6-v2` and `bge-small-en-v1.5`, measure recall@1 on the 50
    questions with and without a query instruction. Explain why the instruction matters for one model and
    not the other.
11. **Dependency audit.** For your project's framework, list the packages it installs, their total size,
    and the five largest; identify which ones your code never imports.
12. **Decision record.** Write a one-page architecture decision record choosing between the plain SDK and
    a framework for a system you know, using the costs and benefits of §7.1 and evidence of the kind §7.14
    collected.

---

## 7.20 References and Further Reading

Framework APIs change quickly; prefer each project's current documentation to any tutorial, and check the
version an example was written for.

**Provider SDKs and APIs**
- OpenAI Python SDK: https://github.com/openai/openai-python
- OpenAI API reference, Chat Completions and Responses: https://platform.openai.com/docs/api-reference
- Anthropic Python SDK: https://github.com/anthropics/anthropic-sdk-python
- Anthropic, *Messages API* and feature guides (tool use, structured outputs, prompt caching, streaming):
  https://platform.claude.com/docs/en/api/messages
- Anthropic, *Pricing*: https://platform.claude.com/docs/en/about-claude/pricing

**Abstraction layers and gateways**
- LiteLLM documentation: https://docs.litellm.ai/
- LiteLLM repository: https://github.com/BerriAI/litellm

**Frameworks**
- LangChain documentation (Python): https://docs.langchain.com/oss/python/langchain/overview
- LangGraph documentation (Python): https://docs.langchain.com/oss/python/langgraph/overview
- LangChain repository: https://github.com/langchain-ai/langchain
- LangGraph repository: https://github.com/langchain-ai/langgraph
- LlamaIndex documentation: https://developers.llamaindex.ai/python/framework/
- LlamaIndex repository: https://github.com/run-llama/llama_index
- Haystack documentation: https://docs.haystack.deepset.ai/docs/intro
- Haystack repository: https://github.com/deepset-ai/haystack
- Pydantic AI documentation: https://ai.pydantic.dev/
- Pydantic AI repository: https://github.com/pydantic/pydantic-ai

**Hugging Face libraries**
- Transformers documentation: https://huggingface.co/docs/transformers/index
- Datasets documentation: https://huggingface.co/docs/datasets/index
- Sentence Transformers documentation: https://sbert.net/
- Hugging Face Hub, revisions and downloading files: https://huggingface.co/docs/huggingface_hub/guides/download

**Serving engines with OpenAI-compatible APIs**
- vLLM, OpenAI-compatible server: https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html
- Ollama, OpenAI compatibility: https://docs.ollama.com/api/openai-compatibility
- llama.cpp server: https://github.com/ggml-org/llama.cpp/tree/master/tools/server

**Constrained decoding and observability**
- Outlines documentation: https://dottxt-ai.github.io/outlines/
- Willard and Louf, *Efficient Guided Generation for Large Language Models* (2023): https://arxiv.org/abs/2307.09702
- OpenTelemetry semantic conventions for generative AI: https://opentelemetry.io/docs/specs/semconv/gen-ai/
- LangSmith documentation: https://docs.langchain.com/langsmith/home
- Pydantic Logfire documentation: https://logfire.pydantic.dev/docs/
