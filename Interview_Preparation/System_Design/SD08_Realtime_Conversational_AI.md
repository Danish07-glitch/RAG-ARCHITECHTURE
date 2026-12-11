# SD08 — Real-Time Conversational AI: A Voice Support Line

> **Difficulty:** Hard · **Time:** 60 minutes · **Chapters:** 9, 10, 11 · **Roadmap:** week 21, again in
> week 26
>
> A worked answer that follows the [framework](../08_AI_System_Design_Framework.md). Estimates are
> arithmetic on the stated assumptions; prices are those checked for §11.17 on 7 December 2026. Latencies
> in this answer are budgets to be measured, not measurements.

## The Prompt

"Design a voice assistant that answers a broadband provider's support line. Callers speak naturally and
can interrupt. The assistant checks the account, walks through troubleshooting, books technician visits,
and hands over to a person when it should."

---

## 1. Clarify

| Question | Assumption for this answer |
|---|---|
| Traffic? | 100,000 calls a day, 4 minutes on average; the busiest hour carries 10% of the day |
| Channels? | Phone calls first; an in-app voice button later |
| What can it do? | Read account and outage status, run scripted troubleshooting, book and move visits; no billing changes |
| Responsiveness? | First audio within about one second of the caller finishing, at the median |
| Languages? | English first, two more within a year |
| Identity? | The caller must be verified before account details are read or changed |
| Recording? | Callers are told; transcripts kept for 90 days for quality review |

## 2. Requirements

**Functional.** Answer calls; understand speech in noisy conditions; reply with natural speech; handle
interruptions; verify identity; call account, outage and scheduling tools; confirm actions before taking
them; transfer to a person with a summary; record transcripts with consent.

**Non-functional.** The wait between the caller's last word and the first reply audio is the product's
main metric; calls must not drop during deployments; containment (calls resolved without a person) must
not be bought with unresolved problems; personal data controls as for any contact center.

## 3. Estimates

- **Concurrency.** The busiest hour has 10,000 calls, 2.8 a second; at 4 minutes each, Little's law gives
  about 670 calls in progress. Each call holds an audio stream in both directions for its whole length:
  capacity is counted in concurrent calls, not requests per second.
- **Model calls.** At 15 caller turns per call, 1.5 million LLM calls a day, about 42 a second at peak.
  Each turn sends a 2,000-token cached prefix (instructions and tool definitions), 1,500 tokens of history
  and returns about 60 tokens, since spoken replies are short. On Sonnet 5.5 that is \$0.0038 a turn,
  \$0.057 a call, \$171,000 a month; on Haiku 5.5, \$0.00019 a turn, about \$0.003 a call, \$8,550 a
  month.
- **Speech.** 400,000 call-minutes a day. Speech-to-text and text-to-speech vendors price by minute or by
  character; every cent per minute of combined speech cost adds \$4,000 a day, so speech can cost as much
  as the language model. Use your vendor's list prices.
- **Bandwidth.** Telephone audio (G.711) is 8,000 samples a second at 8 bits, 64 kbit/s each way: about 85
  Mbit/s for 670 calls in both directions. Small; the difficulty is latency and jitter, not volume.
- **Latency budget** to first audio: endpointing 300 ms, final transcript 100 ms, LLM to the end of its
  first sentence 400 ms, synthesis of the first audio 150 ms, network and buffers 100 ms: 1,050 ms. Every
  stage needs its own budget and its own measurement.

## 4. Baseline Architecture

```mermaid
flowchart LR
    C["Caller"] <--> TEL["Telephony<br/>provider"]
    TEL <--> VS["Voice session server<br/>(one per call: VAD,<br/>barge-in, buffers)"]
    VS <--> STT["Streaming<br/>speech-to-text"]
    VS <--> DM["Dialogue service<br/>LLM + tools"]
    VS <--> TTS["Streaming<br/>text-to-speech"]
    DM --> TL["Tools: identity,<br/>account, outages,<br/>scheduling"]
    DM --> KB[("Troubleshooting<br/>guides (RAG)")]
    DM --> ST[("Call state<br/>and transcript")]
    VS --> HO["Handoff to<br/>agent queue"]
```

*Figure SD8.1 — A streamed cascade. The session server owns the call's audio and timing; the dialogue
service is stateless per turn and keeps the conversation in a store, so a transfer or a new server can
pick it up.*

A turn: the caller speaks while streaming speech-to-text produces partial transcripts; the turn detector
decides the caller has finished; the dialogue service sends the final transcript with the history to the
LLM; its reply is cut into sentences as it streams, and each sentence is synthesized and played while the
next is written (§10.8). If the caller speaks during playback, the session server stops the audio and
cancels generation and synthesis.

## 5. Deep Dives

### Where the second goes

Streaming at every stage turns the sum of the stages into the sum of their first pieces (Figure 10.11).
The levers, stage by stage: a semantic turn detector, so the silence threshold can be shorter without
cutting people off; streaming speech-to-text, so the final transcript is nearly ready at the end of the
turn; a short cached prefix and a small, fast model for most turns, with instructions to open with a short
sentence; synthesis that starts on the first sentence; all services in one region near the telephony
provider's entry point. Tool calls add whole round trips: the assistant says a short phrase ("Let me check
your line") before a slow tool runs, so silence never signals a fault. Starting the LLM on a likely-final
partial transcript saves more, at the cost of calls thrown away when the caller continues. Measure the gap
from the caller's last word to the first audio on the session server, per stage, at the median and 95th
percentile.

### Turn-taking, interruptions and echoes

Barge-in: detect speech during playback, stop the audio at once, cancel what remains, and store in the
history only what was played, so the model does not believe the caller heard words that were cut off
(§10.8). Not every sound is an interruption: short acknowledgements ("mm-hm") and background noise should
not stop the reply, so require a minimum duration or a recognized word. The phone network and WebRTC
clients provide echo cancellation, which keeps the assistant from hearing, and answering, itself.

### Sessions, scaling and deployments

A call is a long-lived, stateful connection to one session server. Unlike chat turns, which any replica
can serve (§11.9), it cannot move, so deployments drain: stop sending new calls to a server and let its
calls finish, which needs a drain window longer than nearly every call. Store the conversation state
outside the server, so a transfer, or a recovery after a crash, keeps the context. Scale session servers
on concurrent calls and CPU; scale speech services on concurrent streams, which hosted vendors limit per
account, so quotas are part of capacity planning.

### Acting safely by voice

A voice is not an identity: cloned voices are realistic (§10.6), so verify with a one-time code sent to
the account's phone or with account details, before any tool reads or changes the account. Speech
recognition errs most on what matters (numbers, names, addresses), so read values back and confirm before
acting ("Tuesday between eight and twelve at 14 Mill Lane; shall I book it?"), and accept keypad digits
for account numbers. Tools are allow-listed and scoped to the verified customer (§9.3, §9.16). Hand over
to a person when the caller asks, when the assistant has misunderstood twice, or for intents marked
high-risk, and pass a summary with the transcript so the caller does not repeat themselves (§9.13).

### Cascade or speech-to-speech

A speech-to-speech model removes the transcription step and hears tone, and its authors report latencies
far below a cascade's (§10.8). The cascade keeps text in the middle, which can be logged, checked, used
for tool calls and evaluated stage by stage, and its language model can be the most capable available. For
a support line that acts on accounts, start with the cascade; evaluate a speech-to-speech model on
recorded calls once its tool use and controls meet the same bar.

## 6. Evaluation

Each stage separately: word error rate on recorded calls (with consent), split by line quality, accent and
noise, with normalized text (§10.5), and the accuracy of entities such as account numbers and dates, which
word error rate hides; synthesis intelligibility, by transcribing it back and with listener ratings
(§10.6). The whole system end to end: simulated callers, an LLM following a scenario script and spoken
through text-to-speech, run through the real pipeline with task-success checks, before every change. In
production: time to first audio, false and missed barge-ins, transfer rate, and containment paired with
repeat calls within seven days, since a call that ends without a transfer may still have failed.

## 7. Operations

| Failure | Mitigation |
|---|---|
| Speech vendor slow or down | Second vendor; if both fail, route new calls to people |
| LLM latency spike | Smaller model for the turn; shorter history; filler phrase |
| Session server crash | Calls on it drop: spread calls, offer a callback, resume context from the store |
| Noisy line, repeated misrecognition | Confirm entities, keypad input, hand over after two failures |
| Injected instructions in speech | Tools gated by verified identity and confirmations (§9.16) |
| Personal data in transcripts | Redaction, 90-day retention, access logging (§11.16) |

## 8. Trade-offs

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Architecture | Streamed cascade | Speech-to-speech model | Inspectable text, tool use, stage-by-stage evaluation |
| Turn detection | Silence plus a semantic detector | Silence alone | Shorter waits without cutting people off |
| Speech models | Hosted streaming services | Self-hosted models | Latency and operations first; revisit at scale or for data control |
| LLM | Small model, larger one for hard turns | Large model for every turn | 20-fold cost; spoken replies are short |
| What to keep | Transcripts | Full audio | Less personal data; audio only for sampled quality review with consent |

## 9. Follow-up Questions

- *Cut another 300 ms.* (Speculative generation on partial transcripts, shorter endpointing with a better
  turn detector, a smaller model, synthesis co-located with the session server.)
- *Add two languages.* (Language identification on the first turn, models and voices per language,
  evaluation sets per language; do not assume English results carry over.)
- *How do you test without customers?* (Simulated callers with scripted goals and personas, with added
  noise and accents.)
- *Who is accountable for a wrong booking?* (Confirmations recorded in the transcript, tools that log
  their inputs, and an easy route to a person.)
- *What changes for an in-app assistant?* (WebRTC transport with echo cancellation, a visual channel for
  confirmations, and better audio than a phone line.)

## 10. What a Strong Answer Includes

- A latency budget per stage, and streaming at every stage.
- Barge-in that cancels work and corrects the history.
- Capacity in concurrent calls, with draining deployments.
- Identity verification and spoken confirmations before actions.
- Containment measured together with repeat calls.

**Go deeper:** §9.3, §9.13, §9.16, §10.5, §10.6, §10.8, §11.4, §11.9, §11.16 · [File
07](../07_Production_Troubleshooting_Cost_and_Latency.md), Q98, Q113 · Labs 10.5 and 10.6 (ASR under
noise; interruptions in a voice assistant).
