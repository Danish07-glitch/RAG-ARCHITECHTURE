# Course Build — Progress Tracker & Authoring Blueprint

This file is the single source of truth for building the course. It tracks status, fixes the
chapter/section numbering (so cross-references stay correct), records verified library APIs,
and defines the authoring conventions every file must follow.

---

## 1. Status

Legend: ⬜ not started · 🟨 in progress · ✅ complete · 🔍 verified (code/diagrams/links checked)

| # | File | Status | Notes |
|---|------|--------|-------|
| — | `README.md` | ✅ | Course overview & how to use |
| 0 | `00_Course_Roadmap.md` | ✅ | Written 2026-12-09: 26 weeks × 10–12 h as a *core pass* (CORE sections closely, ADVANCED via plain-words/takeaway boxes, RESEARCH optional) + a 5-week extension (W27–31: capstone M3–M6, elective P4 or P6, depth pass); arithmetic shown (chapters ≈250–300 h at full depth, P1–P7 ≈80 h, P8 55–70 h); every week has topics, objectives, must-know/advanced/research reading, further reading (titles from chapter reference lists only), labs, project, outcome, interview; milestone assessment after every level (checkpoint, lab from a blank file, explain aloud, committed artifact); Figure 0.2; project time budgets table. Links to `Interview_Preparation/README.md` and `Projects/README.md` resolve (2026-12-10) |
| 1 | `01_Math_and_ML_Foundations.md` | ✅ | Level 1 — outputs computed (numpy/torch) |
| 2 | `02_Deep_Learning_and_NLP.md` | ✅ | Level 2 — all outputs computed (BPE, tiktoken, attention, RoPE, mini-GPT + ablations, SST-2) |
| 3 | `03_Large_Language_Models.md` | ✅ | Level 3 — complete (224 KB, 14 figures); strict outputs verified with check_outputs; INFO listings from real runs; figures inspected in PDF |
| 4 | `04_Prompt_Engineering.md` | ✅ | Level 4 — complete (193 KB, 8 figures, 21 Python listings); 4 strict outputs verified with check_outputs; INFO outputs from real runs of the exact listings; 57 external links OK; figures inspected in PDF |
| 5 | `05_Embeddings_and_Vector_Databases.md` | ✅ | Level 5 — complete (249 KB, 12 figures, 24 Python listings, 76 PDF pages); every output is the log of a real run of the exact listing (later edits were formatting only, proven by AST comparison, and 6 scripts were re-run to confirm identical output); pgvector/Pinecone/Weaviate listings checked by parser/introspection, not executed; 53 external links OK (5 ACM/publisher DOIs answer 403 to bots); figures inspected in PDF. Work dir: scratchpad/ch5 |
| 6 | `06_Retrieval_Augmented_Generation.md` | ✅ | Level 6 — complete (404 KB, 30 listings, 19 figures, 19 measured discussions); every output is the log of a real run of the exact listing; **study aids added 2026-12-09** (How to Study guide + jargon buster, 23 plain-words boxes, 23 key-takeaway boxes, Revision Sheet) via `study.md` + `study_inject.py`; figures inspected in PDF (Fig 6.2/6.4 subgraph titles shortened); code blocks OK; 58 external links OK. Interview README link resolves (2026-12-10). Work dir: scratchpad/ch6 |
| 7 | `07_Frameworks_and_Ecosystem.md` | ✅ | Level 7 — complete 2026-12-09 (214 KB, 25 listings, 3 figures, 15 measured discussions, study aids). All runs done (phase C 2026-12-07/08); litellm_demo re-run after its reformat (only a timing changed: 10.9→10.5 s, fill updated); anthropic_basics tool example A-1042→B-7731 (consistent with the §7.2 probe lesson; stub test re-run, quoted definition updated); offline tests pass; code blocks + imports OK; 29 external links OK; figures inspected (Fig 7.2 title shortened). Work dir: scratchpad/ch7 |
| 8 | `08_Fine_Tuning_and_Customization.md` | ✅ | Level 8 — complete (236 KB, 16 listings, 6 figures, 14 fills incl. the scoreboard of §8.16; work dir scratchpad/ch8); 39 arXiv refs verified; **study aids** (How to Study guide + jargon buster, 16 plain-words boxes, 16 key-takeaways boxes, Revision Sheet after §8.16). Every output is the log of a real run of the exact listing (run_ch8.sh queue 2026-12-09/10 on the laptop CPU, `run_ch8.times`: 10 h 21 min in all); four logs reformatted by `reformat_logs.py` to match print-only script edits; grpo_trec rerun (v2, six worked examples); distill rerun 2026-12-10 for its print format (first run took 13.7 h at 9.0 s/question with the same code, probably machine load; rerun 58 min at 480 ms/question; identical accuracies). Not measured: DPO degenerate-reply count. Checks: no placeholders, widths clean (only Mermaid lines over), 16 code blocks + imports OK, local links OK (53 external URLs not re-checked); test PDF 84 pages, scoreboard pages inspected |
| 9 | `09_AI_Agents_and_Agentic_Systems.md` | ✅ | Level 9 — assembled 2026-12-09 from scratchpad/ch9 (297 KB, 19 listings, 17 figures with captions, 12 measured discussions, study aids 9.1–9.17 + guide + revision sheet; PDF 96 pages, every figure inspected; Fig 9.2 re-laid out with Model above the runtime and Fig 9.14 made top-to-bottom so node text is legible). REACT_DISCUSSION written from `react_vs_native.log` plus the diagnostic `react_diag.py` (`react_diag.out`, not a listing: raw ReAct replies for 4 tasks, greedy decoding): function-call syntax `get_order(A-1002)` the regex rejects, a whole invented trajectory in one reply (stop sequence never fires), an invented tool `search_stock` then drift, a correct answer without `Final Answer:`. Code/import check all OK; the `Interview_Preparation/README.md` link resolves (2026-12-10) |
| 10 | `10_Multimodal_Generative_AI.md` | ✅ | Level 10 — assembled 2026-12-11 from scratchpad/ch10 (272 KB, 15 listings, 16 figures, 11 measured discussions, study aids 10.1–10.12 + guide + revision sheet with the runs' numbers; PDF 82 pages, figures 10.5, 10.11 and 10.16 inspected). Every output is the log of a real run of the exact listing (run_ch10.sh queue 2026-12-10/11 on the laptop CPU, `run_ch10.times`: 1 h 59 min in all, 52 min of it smolvlm_vqa). Reruns: doc_ocr, after the VLM's total column read 0.00 because of the reply format, not the reading (two counts added: 37 of 40 replies held the right total, 0 of 40 were valid JSON with the requested keys; all scores identical); voice_pipeline, after a timing mark was found set after synthesis for one-sentence replies (fixed; transcripts and answers identical). Seven over-width output lines re-broken in the scripts and the clean logs, values unchanged (`todo_ch10.md`). `claude_vision.py` ran offline (token table); its API path is stub-tested only and was not called. Chapter text corrected where runs contradicted it (mixed-index centering, §10.10/§10.14/§10.15). Checks: no placeholders, widths clean (only Mermaid lines over), no unescaped currency, 15 code blocks with imports OK, local links resolve |
| 11 | `11_Production_GenAI_Engineering.md` | ✅ | Level 11 — assembled 2026-12-09 from scratchpad/ch11 (437 KB, 40 listings, 14 figures with captions, 20 measured discussions, study aids 11.1–11.18 + guide + revision sheet; PDF 144 pages, every figure inspected). All 22 logs newer than their code and `svc/`. Re-runs on an idle CPU: `async_vs_sync.py` now uses aiohttp (httpx's client was the bottleneck above ~100 concurrent requests; server handler times stayed 0.51 s) and matches ⌈n/40⌉ and ⌈n/16⌉ waves exactly; `batching_sim.py` fixed (tokens only for running sequences, rates 0.02–0.08 req/s). §11.23: 10 arXiv titles match, links 200 except two DOI links (bot-blocked) and the example `attacker.example`; OpenAI gpt-6.2-sol price verified against OpenAI's launch post. Interview_Preparation/README.md link resolves (2026-12-10) |
| 12 | `12_LLMOps_Evaluation_and_Deployment.md` | ✅ | Level 12 — assembled 2026-12-11 from scratchpad/ch12 (335 KB, 35 listings with 19 outputs, 3 figures, 12 measured discussions, study aids (plain-words boxes, takeaways, guide, revision sheet) with the runs' numbers; PDF 107 pages, figures 12.1–12.3 and the DeepEval results table inspected). Every output is the log of a real run on the laptop CPU (`ch12/run_ch12.times`; the last good runs take 2.5 h in all: ragas_local 52 min, halluc_detect 51, judge_bias 24, eval_noise 9, decode_roofline 7, tracking 6, the rest under 2). A reboot at 03:15 on 2026-12-11 killed the queue; halluc_detect was cut to 150 answers per task (450 RAGTruth answers) and the queue restarted. Reruns: judge_bias (ZeroDivisionError on an empty subset fixed, two wide prints split; numbers identical), tracking (a datasets Column was not JSON-serializable → `list()`), test_deepeval (compact `--display failing` output; the raw log's local paths removed by a cleaning script), decode_roofline (the first bandwidth probe was single-threaded NumPy, 4.0 GB/s, which made decoding look 4× faster than the bound; now a multi-threaded torch sum, 31.8 GB/s; §12.16 explains the first attempt). `assemble.py` marker regex now allows hyphens (`llm-server.yaml` had stayed unexpanded; the same regex in ch9–11 and ch13 left no markers in the book). Not run: the G-Eval test (needs ANTHROPIC_API_KEY; shown as skipped). RAGAS with the local judge scored 37 of 40 answers (2 exceptions, 1 NaN; reported in the text). Deviations kept: kubeconform/hadolint downloads denied by the auto-mode classifier → manifests validated with check-jsonschema against the v1.37 strict schemas; Dockerfile not built (no Docker engine), lock and base-image digests checked instead. Cloud/GitHub/K8s/GPU facts verified in `ch12/facts_cloud.md`. Checks: widths (only mermaid lines and 4 long GitHub URLs over), 20 Python blocks import-checked, 59 external links OK, 2 DOIs answer 403 (publisher restriction, links correct) |
| 13 | `13_Capstone_and_Career_Launch.md` | ✅ | Capstone & career chapter — assembled 2026-12-09 from scratchpad/ch13 (96 KB, 3 listings with real logs: `portfolio_check.py` (ci_demo 7/15, weekend_rag 1/15, question_classifier 15/15), `eval_report.py` (per-slice Wilson + paired bootstrap + McNemar; matches §12.9), `bullet_lint.py` (3 bullets from measured course results 6/6; drafts 1–4/6); 5 figures inspected in PDF (13.2/13.3/13.4 re-laid out); study aids 13.1–13.6 + guide + revision sheet; unnumbered References). External facts verified 2026-12-09 in `ch13/facts_ch13.md` (GitHub large-file/push-protection/sensitive-data/pinning docs, Spider/BIRD/Chinook/GOV.UK licences, HF Spaces terms, Claude deprecations). Code blocks OK; 26 external links OK; links to `Projects/P8_Enterprise_AI_Assistant.md` and `Interview_Preparation/README.md` resolve (2026-12-10) |
| P | `Projects/README.md` + P1–P8 | ✅ | 8 projects × 17 sections (work dirs scratchpad/projects/pN, `assemble_project.py N`). ✅ README, P1, P2, P3, P7, P8 (2026-12-10): code tested with fakes (P1 9, P2 13, P3 8, P7 9, P8 13 tests passed), mutation checks per guide (P8: 15 of 15 caught), P2 SciFact ablation real run (hybrid 0.714, 56 min), P8 compose/workflow schema-checked + actionlint (not run; Dockerfile not built). P1/P2 pyproject gained a hatchling build backend (uv flat-layout error reproduced; note added to P3). ✅ P4 (2026-12-10, work dir projects/p4): purchase-request workflow, LangGraph graph with SqliteSaver + inbox, 3 narrow agents (intake, vendor with read-only tools, brief with number check), policy as a pure function, idempotent ERP writes, atomic task claims, expiry, FastAPI, audit, per-step evaluation; 28 tests passed (scripted model, plugin autoload off), 24 of 24 mutations caught (`p4/mutation.log`); `models.py` and `run_workflow.py` not run against a model server (labelled in the guide), Postgres DDL not executed; PDF test 30 pages, figures inspected. ✅ P5 (2026-12-11, work dir projects/p5): Banking77 intent router (77 intents, 1,001 test messages); embeddings + logistic regression 0.860 vs Qwen2.5-0.5B prompted 0.246 (116 invalid replies) vs LoRA fine-tuned 0.849 (386 steps, 65 min on the CPU; 46 prompt tokens instead of 423, 432 ms instead of 1,936 ms); McNemar, dev-set thresholds, accuracy at coverage (fine-tuned 0.967 at 69.5% vs embeddings 0.945 at 74.1%); FastAPI router; 9 tests passed, 21 of 21 mutations caught (first round 20 of 21: the reversed `at_coverage` ranking was missed, an assertion was added). Two crashes, both fixed in the code and rerun, never patched by hand: the manifest's revision lookup (`_commit_hash` AttributeError after 66 min of training → `try_to_load_from_cache`, retrained) and the prompt-token count (a dict's keys counted → tokens of the chat template; resumed from the saved adapter and `runs/`). Postgres DDL not executed; PDF test 26 pages, figures P5.1/P5.2 inspected. ✅ P6 (2026-12-11, work dir projects/p6): invoice intake with per-page routing (text layer, own OCR, vision model), template extractor, checks in code, review queue, idempotent acceptance (file hash + unique vendor/number index); 28 tests passed, 33 of 33 mutations caught (first round 31 of 33; two tests added); synthetic run 100 invoices × 6 conditions (14.5 min; rerun with UTF-8 output and wider tables, decisions identical): 300 accepted, 6 with a wrong field (4 descriptions, 2 invoice numbers, one also a date), none with a wrong amount; trusting a stale hidden layer accepted 2 wrong of 10. `models.py` / `--model` path not run against a model server, Postgres DDL not executed; PDF test 33 pages, figures P6.1/P6.2 inspected |
| I | `Interview_Preparation/` (README, 01–08, System_Design/SD01–SD10) | ✅ | All 19 files written 2026-12-10 (work dir scratchpad/interview): 204 questions and problems, 42 Easy / 136 Medium / 26 Hard (GenAI Q1–Q120: 04 30, 05 35, 06 30, 07 25; 01 28 coding + Python, 02 30 backend + SQL, 03 26 ML); file 08 framework (Figure I8.1) and SD01–SD10 worked designs (Figures SD1.1–SD10.1; every estimate recomputed by script; prices from §11.17; no GPU price assumed, SD10 uses break-even prices). Code in 01–03 assembled byte-identical from the files that ran (01: 166 tests pass; 03: 39 tests against torch/sklearn/scipy; 02: SQL results recomputed in Python). README: loop structure, expectations by level, rubric, answer shapes, weekly use, sprint, progress table. qa_format idempotent, widths and `$` scans clean; Part V test PDF 143 pages, 11 diagrams render, SD figures inspected (SD7.1 and SD9.1 re-laid out top-down); local links resolve, those to Chapter 12 too since its assembly on 2026-12-11; its quoted §12.9 numbers match the chapter. Header blockquotes split into two paragraphs. Roadmap weeks 21–25 now name SD04–SD10. GRPO result filled in 06 Q77; distill numbers (0.620/0.656/0.914 in 06 Q72 and 03 M18) confirmed by the 2026-12-10 rerun |
| G | `Glossary.md` | ✅ | Written 2026-12-10: 307 terms, A–Z tables (term, meaning, linked §); meanings reuse the chapters' jargon busters (Ch6–13, Ch10 from `ch10/study.md`) plus Ch1–5 terms from their bold first uses; every § resolved by script (`scratchpad/glossary/glossary_build.py` then `glossary_write.py`: fixed refs checked against section text, hint refs = first bold use) and the misses reviewed by hand; widths/`$` clean; PDF test 16 pages. Links to Ch8/10/12 resolve when those chapters are assembled; if their section numbers change, re-run the build |
| R | `Resources/README.md`, `Resources/Papers.md` | ✅ | Written 2026-12-10 from the chapters' own References sections, no new URLs (`scratchpad/resources/extract_refs.py` → `refs.json`, 682 items; `build_resources.py` classifies, `render_resources.py` writes). README: 242 resources (241 links + one print book) in 17 sections (courses/books, provider docs, frameworks, serving, vector DBs, agents, multimodal, eval, observability, security, backend, deployment, CI/CD, standards, essays, lab models/datasets, staying current), Start Here table of 12 with notes, Chapters column linked. Papers: 361 unique papers by first citing chapter and its reference group (55 cited in several chapters), year column, How to Read a Paper, 25 to read first with notes. Widths/`$` clean; PDF test 36 pages. Local links to Ch8/10/12 resolve when assembled; external URLs not re-checked here (run `check_links.py --external` before release); if a chapter's references change, re-run the three scripts. External URLs checked 2026-12-11 with the whole course (see row V). The GloVe row of Papers.md was changed by hand to ACL Anthology D14-1162 (nlp.stanford.edu timed out from here; Ch2 now cites both), so `refs.json` is one link behind until the scripts are re-run |
| D | `Diagrams/` (auto-extracted `.mmd` + index) | ✅ | `tools/extract_diagrams.py` re-run 2026-12-11 after the last assembly: 167 diagrams from 35 source files, every one matched to its caption (the caption pattern now accepts `Figure P.1`, which had been listed without a caption) |
| B | `tools/build_pdf.py` → `GenAI_Engineering_Course.pdf` | ✅ | Full book built 2026-12-11: 46 Markdown files, 1,420 pages, 99 MB, all 167 diagrams and all math rendered, 1,757 bookmarks, 327 TOC entries numbered; about 4 min per build (Playwright + Edge, Mermaid, Pygments; file list in `tools/course_manifest.py`). Fixes 2026-12-11: part bookmarks renamed after printing (Chromium joined the label and name spans into "PART IFoundations"; aria-label and hidden separators are ignored), Front Matter and Appendices pages show their name once, a PDF held open by a viewer now gives a message instead of a traceback. The last build's finishing step was blocked by Acrobat Reader holding the file and was applied once it was closed (`_set_metadata` on the built file): title and subtitle set, opens with bookmarks, 7 part bookmarks named |
| V | Verification: code syntax/imports, outputs, Mermaid render, links | ✅ | `check_code_blocks.py --imports` (run with venv-verify), `check_outputs.py <chapter>` (runs listings, diffs vs "Expected output"; run from scratchpad with venv-verify), `check_links.py [--external]` | Final pass 2026-12-11: local links resolve across the course (links point to files, no anchors); every § reference and every Figure reference in every file resolves to a heading or caption (scripted check, 0 missing); external: 629 unique URLs checked, 617 OK, 11 restricted (DOI/publisher pages answering 403 to scripts, links correct), 1 unreachable (nlp.stanford.edu connect timeout while other stanford.edu hosts answered; the GloVe paper now also links ACL Anthology D14-1162). Per-chapter code and output checks are in each row |

---

## 2. Authoring Conventions (follow in every file)

**Reader**: ~3 yrs full-stack Python engineer (Django/Flask/FastAPI, React/Vue, Postgres/MySQL,
Redis/RabbitMQ/Celery, AWS/Azure basics, Docker/K8s, Databricks). Never teach basic Python, REST,
or frontend. Assume no expensive GPU: prefer CPU/local (Ollama, llama.cpp, small HF models), free
Colab T4 when a GPU is truly needed.

**Voice**: textbook prose addressed to "you"; explain *why* and *how it works*, not just *what*.
No filler, no marketing tone, no "In today's fast-paced world". Concrete numbers come from
formulas shown in the text. Never fabricate benchmarks, statistics, or company-specific interview
questions — questions are "representative", never attributed to a company.

**Chapter skeleton** (Levels 1–12):
```
# Chapter N — Title
> blockquote: Level N of 12 · Estimated time · Prerequisites · What you will build
## Chapter at a Glance          (learning objectives + Priority Map table: Topic | Priority | Interview relevance)
## N.1 … N.k                    (numbered sections; h3 inside are unnumbered)
## N.x Hands-On Labs
## N.x Knowledge Checkpoint     (questions with answers in <details>)
## N.x Interview Questions      (chapter-specific; big bank lives in Interview_Preparation/)
## N.x Exercises
## N.x References & Further Reading
```
Priority labels (text, not emoji): **CORE** (must-know), **ADVANCED**, **RESEARCH** (optional).
Interview relevance: **High / Medium / Low** (editorial judgment, stated as such).

**Major-concept pattern** (use for every major concept, adapt headings naturally):
theory → why it matters → diagram → simple implementation → production-grade implementation →
line-by-line notes where needed → expected input/output → common mistakes → production
considerations. Exercises & interview questions are collected at chapter end.

**Callouts** (GitHub alert syntax — the PDF build styles them):
- `> [!NOTE]` deeper insight · `> [!TIP]` production/engineering tip · `> [!WARNING]` common mistake
- `> [!IMPORTANT]` start text with `**Interview focus:**` for frequently tested topics
- `> [!CAUTION]` security-sensitive guidance

**Study aids (Chapter 6 onward — requested 2026-12-09: "make the course easily understandable for studying").**
Depth stays; these layers sit on top of it so a reader can learn, then revise, without wading through every
paragraph. They are unnumbered, so the section numbering in §4 never changes.
1. `## How to Study This Chapter` — right after "Chapter at a Glance": the one-paragraph big picture, a
   *first pass / second pass* reading path (which sections to read closely, which listings to run, which to
   skim), a time plan, and a **Jargon buster** table (term → one-line plain meaning) for the chapter's new terms.
2. Every numbered content section (not labs/checkpoint/interview/exercises/references) **opens** with
   `> **In plain words.** …` — 2–4 sentences, no jargon that has not been defined, an everyday analogy where
   it genuinely helps (never a misleading one) — and **closes** with
   `> **Key takeaways**` followed by `> - …` bullets (3–5; state measured results with their numbers).
3. `## Revision Sheet` — after the last content section, before Hands-On Labs: the chapter on one page (mental model, decision
   rules, the numbers worth remembering, the top mistakes, five questions to test yourself).
4. Prefer short paragraphs (≤ 6 lines), one idea each; define a term the first time it appears; when a
   paragraph needs a formula or a table to be understood, show the formula or table.
The PDF build styles these blockquotes as their own boxes (`callout-plain`, `callout-takeaways`).

**Diagrams**: Mermaid in ```` ```mermaid ```` fences. Immediately after every diagram, a caption line:
`*Figure N.M — Caption text.*` (projects: `*Figure P1.2 — …*`, interview: `*Figure SD3.1 — …*`).
After the caption, explain each component and the data flow. Prefer several small diagrams over
one overloaded diagram. Mermaid rules for safe rendering: quote labels containing special chars
(`A["Embed (bge-small)"]`), avoid `end` as a bare node id, no HTML except `<br/>`, keep
`sequenceDiagram` participant aliases short.

**Code**: Python 3.11+, type hints, Pydantic v2, async where natural. Every block has a language tag
(`python`, `bash`, `sql`, `yaml`, `json`, `text`, `dockerfile`, `toml`). Outputs go in ```` ```text ````
blocks labelled "Expected output" — deterministic outputs must be real (computed); LLM outputs are
marked "illustrative — your output will differ". Model IDs come from config/env, never hard-coded
deep in logic. Secrets only from env/secret managers.

**Cross-references**: "see §5.10" + link to the file (not to anchors): `[Chapter 5](05_Embeddings_and_Vector_Databases.md)`.
From subfolders use `../`. Section numbers MUST match the outline in §4 below.

**Math**: LaTeX — inline `$x$`, display `$$ … $$` on their own lines (GitHub + KaTeX in PDF).
**Currency in prose MUST be escaped**: write `\$4` (never bare `$4`), otherwise `$4/$20` renders as math.
Inside code blocks `$` is literal and needs no escaping.

**Tables**: GitHub pipe tables. **Links**: only authoritative URLs (official docs, arXiv abs pages,
GitHub repos, university course pages, engineering blogs). Run `tools/check_links.py` at the end.

---

## 2b. Cross-Chapter Commitments & Build Notes

**Promises made by finished chapters (later chapters MUST honour them):**
- Ch1: P1/P2/P8 import `eval_stats.py` (Lab 1.4: wilson_interval, bootstrap_ci, paired_bootstrap_diff, mcnemar);
  Ch3 extends the FP-format table to 8/4-bit + FlashAttention; Ch5 covers cosine/dot/Euclidean + Matryoshka;
  Ch8 has a LoRA layer with gradient check + DDP/FSDP; Ch12 automates the error-bar regression gate.
- Ch2 → Ch3: §3.1 scaling laws (Kaplan 2020, Chinchilla 2022) in the data→deployment story; §3.2 implements a
  Llama-style block (RMSNorm, SwiGLU, RoPE, GQA) + MoE at full scale (Ch2 only explained them);
  §3.3 memory arithmetic incl. KV cache for real models; §3.4 chat templates, long context, lost-in-the-middle,
  context extension (PI/NTK/YaRN only previewed in Ch2); §3.6 temperature/top-k/top-p/min-p decoding;
  §3.9 KV cache (mini-GPT `generate` recomputes the window — Ch3 fixes it); §3.11 FlashAttention + serving engines
  (prefill vs decode, compute- vs memory-bound).
- Ch2 → Ch5: `sentence-transformers/all-MiniLM-L6-v2` is the default local embedding model; §5.1 contrastive
  training of embedding models (InfoNCE lineage, Sentence-BERT); §5.4 BM25 analyzers (stemming/stop words);
  §5.5–5.6 hybrid search + cross-encoders as the fix for negation/antonym weakness; §5.6 ColBERT late interaction;
  mention decoder-based embedders (E5-Mistral, Qwen3-Embedding) and MTEB.
- Ch2 → Ch6 §6.5: strip boilerplate (headers/footers/navigation) before embedding (Word2Vec speaker-label lesson).
- Ch2 → Ch8: §8.9 LLM-labelled data distilled into a small classifier; §8.8 dataset hygiene; added special tokens
  are untrained (glitch-token lesson); chat-template mismatch.
- Ch2 → Ch10 §10.1 CLIP contrastive; §10.5 Whisper is encoder–decoder.
- Ch2 → Ch11 §11.16: Unicode Tags-block / zero-width / homoglyph prompt-injection hygiene; never let user text
  become special tokens; §11.17–11.18 log `usage` for cost; §11.6 prefix caching.
- Ch2 → Ch12: "a loss that looks too good is a leak" → eval contamination checks.

- Ch3 → later chapters: §4.4 prompting reasoning models; §4.5 structured outputs / constrained decoding (Outlines,
  XGrammar, provider modes); §6.5 MinHash near-dup removal in ingestion; §6.21 long context vs RAG; §7.4 provider-agnostic
  layer; §8.3 `assistant_only_loss`; §8.7 QLoRA/NF4; §8.9 synthetic data = distillation; §8.11 DPO + GRPO in TRL;
  §8.12 re-run safety evals after fine-tuning (Qi et al. 2023); §8.14 quantize a fine-tuned model for serving;
  §9.3 send only relevant tool schemas; §9.8 history summarization + retrieval over history; §11.6 prompt/prefix caching;
  §11.9/§11.11 replicas + engine tuning; §11.17 caching & batch discounts in cost; §12.3 golden datasets; §12.6–12.8
  faithfulness/hallucination metrics; Ch12 automates contamination checks; P7 gateway routes between providers.
  Ch3 labs: 3.1 inspect/reproduce LLM, 3.2 decoding playground, 3.3 KV cache for mini-GPT, 3.4 quantize & measure,
  3.5 OpenAI-compatible server + TTFT/TPOT bench, 3.6 MMLU with CIs + letter-bias checks.

- Ch4 → later chapters: Ch5 explains the embeddings behind dynamic few-shot (Lab 4.1 kNN with all-MiniLM-L6-v2);
  §6.x faithfulness = "facts may only come from tool results/context" (gift-card hallucination lesson); §7.4 thin
  provider layer generalizes `tool_loop.py` (one registry, two wire formats); §8.15 fine-tuning vs many-shot ICL;
  §9.3 MCP + tool design (descriptions are prompts; send only relevant schemas); §9.13 approval requests for
  risky tool calls (refund > limit); §9.14 tool-selection evals (Ch4 showed "Hi!" flips a 0.5B model's tool call);
  §9.16 permissions from session context, never model arguments; lethal trifecta; dual LLM/CaMeL; §11.2 FastAPI
  service with dependency-injected model client (Lab 4.2 pattern: 422 invalid output vs 503 + Retry-After);
  §11.6 prompt caching (static prefix first); §11.12 retries only for provider errors; §11.16 strip special tokens +
  invisible Unicode, escape delimiters, Prompt Guard-style classifiers; §11.17 cost per request in release gates;
  §12.5 validate LLM judges vs human labels (position/length/self bias); §12.9 regression rate + paired gate
  (`prompt_eval.py` pattern); §12.11 CI workflow (fast fake-LLM tests, then eval gate; SHA-pinned actions; fork
  PRs get no secrets). Real Ch4 results worth reusing: batch calibration 0.560→0.610 (p=0.0025); CoT 4%→29% at
  >40× tokens; extraction valid 32→40/40 but all-fields-right ~6/40; delimited prompt hijacked 50%; best-on-dev
  prompt lost on test (0.626 vs 0.660).
  Ch4 labs: 4.1 few-shot design + calibration (kNN), 4.2 FastAPI extraction service, 4.3 tool assistant with
  guardrails, 4.4 injection red team, 4.5 prompt regression suite in CI.

- Ch5 → later chapters: §6.6 chunking builds on §5.7 (parent–child, chunk headers, contextual retrieval, late
  chunking; structure-aware splitting beat fixed windows; semantic breakpoints lost on stitched docs); §6.8 use
  three-way RRF (BM25 + SPLADE + dense) as the strong baseline; §6.11 evaluate rerankers with paired tests —
  the MS MARCO MiniLM cross-encoder gave no reliable gain on SciFact (rewards term overlap over evidence);
  §6.13/§6.19 relevance ≠ agreement: add an NLI/grounding check (Ch2 negation promise honoured with nuance:
  cross-encoders rank a negation lower but still relevant); §6.14 reuse Lab 5.1's evaluation set and
  `scifact.py` metrics; §6.7 embedding caching/versioning/blue-green re-index (§5.3); P2 (hybrid + rerank)
  must report a no-rerank baseline; §11 tenant-isolation tests, recall canaries vs exact search, sizing
  (§5.13); §12 retrieval metrics + paired bootstrap gates. Ch4's kNN few-shot promise honoured in Lab 5.2.
  Real Ch5 results worth reusing (SciFact nDCG@10, 300 claims): BM25 0.687, MiniLM 0.645, bge-small 0.713,
  SPLADE 0.717, RRF BM25+bge 0.729, 3-way RRF 0.743 (+0.030 vs bge, CI +0.008 to +0.052); CE rerank of RRF
  −0.026 (CI −0.052 to −0.000), 14 pairs/s on CPU; 8-bit lossless, binary −0.087 (−0.053 rescored);
  fine-tuned MiniLM on 919 pairs +0.021 (CI +0.008 to +0.035) in 12 min CPU; chunking 128 vs 250 tokens
  +0.034, recursive vs fixed +0.037, semantic vs recursive −0.028. ANN on 100k MiniLM vectors, 1 core:
  exact 9.47 ms; HNSW M16 ef64 recall@10 0.991 at 0.215 ms; IVF nprobe 64 0.981 at 0.80 ms; IVF-PQ 8 MB,
  0.728 → 0.973 re-ranked. Filtered HNSW: 0.915 at 10% selectivity, 0.486 at 1%, 0.020 for an off-topic
  article; exact search over 90 rows 0.03 ms.
  Ch5 labs: 5.1 benchmark on your documents, 5.2 kNN index for dynamic few-shot, 5.3 chunking study,
  5.4 ANN tuning to a recall target, 5.5 multi-tenant FastAPI + Qdrant service, 5.6 hard-negative mining.

- Ch6 → later chapters: §8.15 RAG vs fine-tuning in depth (§6.1 defers to it); §8.9 trained query-routing
  classifier from labelled queries (§6.20); Ch9 text-to-SQL/dataframe tools for structured data and aggregation
  (§6.1, §6.4); §9.3 tool descriptions are prompts (agentic search tool, §6.18); §9.16 permissions inside tools,
  read-only access for KG text-to-query (§6.17, §6.18); §10.4 OCR/VLM parsing of scanned PDFs and figures (§6.4);
  §11.6 prompt caching: stable prefix first, cache keys by permission set, deletion must purge caches (§6.3,
  §6.5, §6.12, §6.18, §6.21, Lab 6.7); §11.16 PII redaction before indexing + injection via retrieved text
  (§6.5, §6.12); §11.18 per-stage latency (§6.2); Ch11 trace retention/privacy (§6.23); §12.3 golden datasets,
  §12.5 judge validation, §12.6–12.8 faithfulness/hallucination metrics, §12.9 paired regression gates, Ch12
  trace stores/replay (§6.14, §6.23); Interview Preparation SD01–SD10 reuse §6.22's architecture-choice structure
  (use when / advantages / limitations / LLM calls / complexity). P1/P2/P3 build on §6.2 (`rag.py`), §6.8–6.11
  (hybrid + rerank) and §6.18 (agentic loop, `agentic_claude.py` pattern with search_result blocks).
  Real Ch6 results so far: blue-green re-index — MiniLM 0.890 vs bge 0.900 recall@5 (SQuAD, 200 q); bge index
  queried with the MiniLM encoder (same 384 dims) 0.615 with no error; cosine of the two models' vectors for the
  same paragraph 0.26 vs 0.03. Chunking on SQuAD (1,000 q): fixed 128 split 2.6% of answers, overlap 32 → 0;
  R@1 fixed 0.686, +overlap 0.732, recursive 0.772, paragraphs 0.799 (R@5 0.955); title header no effect.
  (Add the rest from the full run: closed-book vs RAG vs oracle, retrieval comparison, query transforms,
  abstention, citations, multi-hop, graph, agentic, adaptive, routing.)
  Ch6 labs: 6.1 RAG over your own documents, 6.2 ingestion with updates/deletes/permissions, 6.3 safe
  embedding-model migration, 6.4 conversational RAG, 6.5 verifiable citations (optional API < \$1), 6.6 debugging
  drill, 6.7 agent vs fixed pipeline (optional API \$5–10).
  Ch6 position (150 SQuAD q, 9+ hard distractors): gold alone 0.713; first of 3 0.580 (p=0.0005); first of 10
  0.607; 5th of 10 0.427 (vs first p=5e-5); last of 10 0.593 (vs first p=0.86) — U-shape reproduced.

- Ch8 → later chapters: §11 multi-LoRA serving (adapter per tenant, `adapter_names` mixed batches, S-LoRA) and
  tenant selection from auth, never request body (§8.17 Lab 8.8, §8.19 Q11); §12.10 registry stores adapter +
  `manifest.json` (base revision, data hash, settings, library versions, eval) + model card (§8.16); §12.9
  release gate = beats current model on target, within limits elsewhere, on the served (quantized) artifact
  (§8.12, §8.14); §12.8 re-run safety evals after every fine-tune (§8.12, Qi 2023); §11.17 distillation +
  confidence routing as a cost lever (§8.9); Ch9 GRPO/RL only where rewards are verifiable (§8.11).

- Ch7 → Ch11/12: §11.12 single retry layer (SDK retries + app retries multiply); §11.3 AsyncOpenAI/AsyncAnthropic in
  FastAPI; §11.6 prompt-cache hit diagnosis (`cache_read_input_tokens` = 0 means the prefix changes); §11.17 batch
  APIs at half price + per-request cost logging; §11.15 gateway/provider keys as secrets, settings from env;
  §11.2 load models in a FastAPI lifespan handler; §11.18 OpenTelemetry tracing; §12.3/§12.9 eval set run after
  every framework/model/prompt upgrade; P7 builds the gateway sketched in §7.5.
- Ch9 → Ch11: agent traces (every step's proposed calls, arguments, results, tokens) and their retention (§9.2,
  §9.4); multi-agent tracing that attributes an error to the agent that introduced it (§9.12); online sampling of
  traces for review (§9.14).
- Ch10 → Ch11/P6: §11.16 PII in images/audio/EXIF metadata and data isolation (§10.2 promises "Chapter 11 covers
  PII protection and data isolation"); injection through images/OCR text (§10.12) belongs in §11.16's threat list;
  P6 builds on §10.2 (typed extraction, Figure 10.4 validation pipeline), §10.4 (page routing, OCR, deskew) and
  §10.12 (chart retrieval); reuse `doc_ocr.py`'s invoice generator and scoring for P6's evaluation.
- Ch13 → P8/Roadmap/Interview: the capstone file is **`Projects/P8_Enterprise_AI_Assistant.md`** (linked from Ch13);
  P8 must keep §13.1's brief: three variants (A policy assistant over GOV.UK pages, OGL v3.0, with invented access
  groups; B support copilot over permissively licensed OSS docs + the Ch9 order/refund backend; C analytics assistant,
  Chinook (MIT) demo + Spider (CC BY-SA 4.0) execution-accuracy eval), F1–F8 functional requirements, NFRs as
  "how you set the target / how you check it" (no copied numbers), Figure 13.1 architecture (principal flows through
  gateway → API → orchestrator → retriever with in-query access filter / tools with permission check + approval queue
  / provider-agnostic model client), milestones M0–M6 with exit checks (55–70 h total reusing P1–P7), the 9-dimension
  rubric. Roadmap (written): P8 M0 starts W21, M1 W24, M2 W25 (capstone week), README/ADRs W26; M3–M6 in the
  extension W27–29 (Ch13 §13.2 and head say so). Every project's section 17 follows §13.4's three lengths (one line, one
  paragraph, two minutes spoken) and bullet anatomy (action, method, result from X to Y, conditions); numbers only from
  that project's own logs. Interview_Preparation/README is linked from §13.5 (dossier, follow-up ladder, STAR).
- Roadmap → Projects: each project guide defines a **core scope** that fits the roadmap's budget and lists extensions:
  P1 10–12 h (W8–11), P2 10–12 h (W13, starts from Lab 5.5, ablation BM25/dense/hybrid/hybrid+rerank), P5 10–12 h
  (W14–16, prompting baseline first), P3 8 h (W18–19, measured against P1's fixed pipeline), P7 8 h (W22–23, fallbacks,
  rate limits, cost ledger), P8 ≈20 h inside 26 weeks (M0–M2 + docs) and 55–70 h in all; P4 and P6 are electives
  (extension W30), 10–12 h each. Projects/README.md must show this table.
- Roadmap → Interview_Preparation: question ranges are fixed by topic — file 04: Q1–10 tokenization/attention/transformer,
  Q11–20 LLM architecture, memory math, context, decoding, Q21–30 alignment, hallucination, KV cache, quantization,
  serving, benchmarks; file 05: Q31–42 prompting, Q43–52 embeddings/vector DBs, Q53–57 RAG architecture/ingestion,
  Q58–65 retrieval, generation, RAG evaluation; file 06: Q66–77 fine-tuning, Q78–87 agents, Q88–95 evaluation/LLMOps;
  file 07: Q96–105 services/async/streaming/caching/rate limits, Q106–120 reliability, security, cost, observability.
  System design: SD01 RAG system (W11), SD02 enterprise search (W13), SD03 agent system (W19); file 08 holds SD01–SD10
  and must include one design per capstone variant (policy assistant, support copilot, analytics/text-to-SQL).

**Real artefacts available in the scratchpad (re-usable outputs):** mini-GPT run log (809,856 params,
val 1.825), ablations (no mask 0.221 val @400 steps; no pos 1.971), SST-2 probe 0.719 vs fine-tune 0.805,
BERT-Mini 11,170,560 params, MiniLM contextual "bank" table, tokenizer tables.
Ch4 (scratchpad/ch4): all experiment logs, `promptopt_results.json` (per-question results, 500 TREC test items),
`assemble.py` + `fill/` (placeholder fills), `swap_listing.py` (replace a listing by its docstring marker),
first-run versions `tools_local_v1.*` / `constrained_v1.*` (the runs that exposed the "Hi!" and leftover-token effects).
Ch5 (scratchpad/ch5): all experiment logs (`*.log` cleaned, `*.raw.log` raw), `cache/` (SciFact and WikiText embeddings, wiki_*.npy/parquet), `assemble.py` + `fill/`, `clean_logs.py` (raw → book log, keeps blank lines), `rewrap.py` (Markdown rewrap at 106 cols; numbered items keep their indent), `shorten_lines.py` (listing reformat with AST-equality proof), diagnostics `rerank_diag.py`, `rrf_ties.py`, `fig53_*.py`.
Housekeeping done 2026-12-11: the stale `_test_ch1.pdf` (the Ch1 test build of 2026-12-04) was removed from the course folder.

**Build/authoring gotchas learned:**
- `scratchpad/ch9/rewrap.py` (copied to ch11) rewraps fills at 106 columns and keeps `code spans` on one line; run it
  on every fill before assembling. Markdown links in prose must be in backticks when they are examples, or they render.
- Our own Redis for Ch11 is not a service: start it with `"C:/Program Files/Redis/redis-server.exe" --port 6390
  --save "" --appendonly no` (background) before any Ch11 run; never touch the user's instance on 6379.
- A study-aid or fill claim must match the log: check per-format or per-condition numbers before writing an
  aggregate (Ch11's 90% phone recall was one format at 0%).
- PDF bookmarks come from the laid-out heading text: block spans inside a heading run together, and
  aria-label or visually hidden text does not help. Rename bookmarks in the pypdf pass instead.
- Python run inside a Bash heredoc: `\` collapses to `\`, so write fix scripts to a file and use raw strings.
- Mermaid: unconnected sibling subgraphs render side-by-side or in REVERSED order — chain them with invisible
  links (`A ~~~ B ~~~ C`) and keep subgraph titles short, about 25 characters at most (longer ones wrap and overlap nodes).
- Rasterize PDF pages only with cwd = scratchpad (find_pages.py writes PNGs to cwd).
- `tools/check_code_blocks.py --imports` must run with `venv-verify` python (lab libs); syntax-only works anywhere.
- Mermaid: long `flowchart LR` chains (>6 nodes) shrink to unreadable size in the PDF — use `flowchart TB` with
  `subgraph … direction LR` rows linked subgraph-to-subgraph (`S1 --> S2`; node links across subgraphs break `direction`).
  Pie charts: no `title` line (it gets clipped); CSS caps pie width at 72%. Big diamonds inflate TB charts — prefer boxes.
- `find_pages.py` needs PyMuPDF → run it with venv-verify python, cwd = scratchpad.
- PyTorch SDPA `is_causal=True` aligns the mask top-left when q_len < k_len (cached decode sees only key 0) — verified.
- Laptop CPU timings drift 10–30% between runs: run all timing listings of one section back to back on an idle CPU
  (never alongside other experiments) and quote ratios from the same session. Batch 2 decodes faster per step than
  batch 1 on this CPU (reproducible).
- Short LR chains (≤4 nodes) render well; TB chains of big boxes waste a page — use LR for ≤4 steps.
- Ch4 local model: `Qwen/Qwen2.5-0.5B-Instruct` (cached); datasets `SetFit/TREC-QC` (coarse labels), `openai/gsm8k` (main).
  `CogComp/trec` fails (dataset script).
- Transformers 5.26 KV cache: pass it as `cache=` and read it from outputs as `out.cache`. Both `past_key_values`
  (argument AND output attribute) and `cache_params` still work but log a deprecation warning. `DynamicCache.crop(-k)`
  drops the last k tokens (a positive argument raises an error); `logits_to_keep=1` computes only the last position.
- SetFit/TREC-QC: integer `label_coarse` ids are NOT alphabetical — map by `label_coarse_original` codes.
- Qwen2.5 generation_config defaults to sampling + repetition_penalty 1.1: pass `do_sample=False,
  repetition_penalty=1.0` for reproducible greedy runs. Qwen2.5-Instruct `eos_token` is `<|im_end|>`.
- Outlines 1.3: `outlines.from_transformers(model, tok)` then `model(prompt, PydanticModel, **gen_kwargs)` → JSON string;
  outlines_core logs torch-dynamo "WON'T CONVERT" warnings on stderr (harmless; filter from logs).
- Local-module imports in listings: add the module name to `LOCAL_MODULES` in tools/check_code_blocks.py.
  `python -I` drops the script's own directory from sys.path — run our own scratch scripts without `-I`.
- Flaky DNS: set `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1` for runs that only need cached models/datasets.
- Python logs written on Windows have CRLF: `tr -d '\r'` before pasting outputs into fill files.
- Use the Edit tool (not heredoc Python) for replacements containing backslashes, e.g. `\n` inside f-strings.
- tools/check_links.py needs the project `.venv` (linkify); `--external` works for one chapter in ~1 minute.
- `Path.write_text` on Windows writes CRLF: use `write_bytes(text.encode())` (or `newline="\n"`) for part/fill files;
  scratchpad/fix_lf.py normalizes a file that already has CRLF.
- assemble.py leftover check: SQL listings contain `@@` (PostgreSQL's tsquery match operator), so test leftovers with
  the placeholder regex `@@(?:[A-Z][A-Z0-9_]*|CODE:[\w./-]+|OUT:[\w./-]+)@@|<!--RESULT:\w+-->`, never with
  `"@@" in body` (inline result placeholders such as `@@CI_128V250@@` contain digits, so `[A-Z_]+` alone would
  miss them). File names need `/` and `-` in the class: without `-`, Ch12's `@@CODE:llm-server.yaml@@` was
  neither expanded nor reported (fixed 2026-12-11 in ch9–13 assemble.py).
- Mermaid: unconnected nodes inside a subgraph share a rank, so they stack vertically under `direction LR` and sit
  side by side under `direction TB`; pick the direction for the layout you want, and link subgraph to subgraph.
- Models stored in bfloat16 load as bfloat16 by default; on this CPU that ran 6.2× slower than float32
  (granite-embedding-30m-sparse) — pass `model_kwargs={"dtype": torch.float32}` for CPU runs.
- run_ch5.sh's log filter keeps "[transformers] Token indices sequence length…" lines and drops any line containing
  "cached" or "it/s]" (HF Trainer loss dicts can share a line with a progress bar): compare each `.raw.log` with its
  filtered `.log` before pasting outputs, and build training-log excerpts from the raw log.
- Never edit a script while run_ch5.sh is running it (Python reads the file at start; edits made after start are not
  in that run's log) — check the script's mtime against the queue's start time before trusting a log.
- Ch6 workflow (scratchpad/ch6): chapter text lives in `part_head.md` + `part_601.md`…`part_628.md`; measured
  discussions in `fill/NAME.md` (`@@NAME@@` lines); listings and logs are pulled in by `@@CODE:file.py@@` and
  `@@OUT:file.log@@`; `assemble.py` asserts no leftover placeholders and no unused fills. `smoke.py <script>`
  runs a listing on a tiny slice (`smoke_all.sh` runs the lot); `run_ch6.sh a.py b.py …` is the full queue
  (one script at a time, raw log → `clean_logs.py` → `<name>.log`, times in `run_ch6.times`). The queue
  order matters: `multihop.py` writes `multihop_results.json`, which `graph_rag.py` and `agentic_rag.py` read.
- Ch8 workflow (scratchpad/ch8): same layout as Ch6 (`part_head.md` + `part_801…821.md`, `fill/`, `assemble.py`
  allows digits in fill names, e.g. NF4_DISCUSSION). `trec.py` (data + batched label scoring) and `sft_lora.py`
  (`train_lora`, `report`, module-level `tok`; experiment under `__main__`) are imported by later listings;
  sft_lora must run before manifest, loss_mask, eval_tuned, merge_adapters, nf4, quantize_tuned. sft_lora writes
  `adapters/trec-N/{training_args,eval}.json` for manifest.py. Reference check: `tools7/arxiv_titles.py PART XML`
  compares cited titles/first authors with one arXiv API response (`export.arxiv.org/api/query?id_list=…`).
- The harness blocks foreground `sleep`: run long jobs with `run_in_background` and wait for the completion
  notification (or use Monitor with an until-loop); never poll in a sleep loop.
- Smoke-test every listing before a multi-hour queue: hard-coded group sizes and labels (e.g. "100 SQuAD
  questions") break or lie on a slice — compute counts from the data.
- Claude/RAGAS listings that need an API key: test them offline against a stub client (`test_*.py` in
  scratchpad/ch6) that checks the request shape and replays recorded response shapes; say "tested against a
  stub" in the text.

---

## 3. Verified Library & Model Facts (checked 2026-12-04)

Use these — do not fall back to older API shapes.

**Installed & introspected versions** (verification venv, `pip install` on 2026-12-04):
openai 3.63 · anthropic 2.17 · langchain 1.5.2 (core 1.9) · langgraph 1.2.25 · langgraph-checkpoint-postgres 3.2.1 ·
pydantic-ai-slim 2.78 · llama-index-core 0.14.26 · haystack-ai **3.5** · litellm 1.112 · transformers 5.26 · trl 1.19 ·
peft 0.22 · datasets 5.0 · sentence-transformers **6.3** · ragas 0.4.4 · deepeval 4.3.7 · qdrant-client 1.20 ·
pinecone 10.3 · chromadb 1.5.9 · faiss-cpu 1.16 · weaviate-client 4.25 · pgvector(py) 0.5.1 · fastapi 0.165 ·
pydantic 2.14 · sse-starlette 3.7 · tenacity 9.2 · redis-py 8.2 · celery 5.7 · torch 2.15 · numpy 2.5 · tiktoken 0.14.

**Introspection findings (authoritative):**
- anthropic 2.x `messages.create` has NO temperature/top_p/top_k params; has `cache_control`, `output_config`, `thinking`.
- openai 3.x `responses.create` has `temperature`, `reasoning`, `text`, `previous_response_id`, `store`; `responses.parse(text_format=)`.
- LangChain `create_agent(model, tools, system_prompt, middleware, response_format, state_schema, context_schema, checkpointer, store, interrupt_before, interrupt_after, debug, name, cache)`;
  middleware classes include PIIMiddleware, SummarizationMiddleware, HumanInTheLoopMiddleware, ModelFallbackMiddleware,
  ModelRetryMiddleware, ToolRetryMiddleware, ModelCallLimitMiddleware, ToolCallLimitMiddleware, LLMToolSelectorMiddleware,
  ContextEditingMiddleware, TodoListMiddleware, ModelRouterMiddleware; `langchain.agents.structured_output.ToolStrategy/ProviderStrategy`.
- LangGraph `add_node(node, action, ..., retry_policy=, cache_policy=, error_handler=, timeout=)`; `compile(checkpointer, cache, store, interrupt_before, interrupt_after)`.
- Pydantic AI `Agent(model, output_type, instructions, system_prompt, deps_type, name, model_settings, retries, tools, toolsets, capabilities, ...)`; run methods run/run_sync/run_stream/run_stream_events/run_stream_sync; `pydantic_ai.models.test.TestModel`.
- Haystack 3.5: core has Pipeline, Document, component, InMemoryDocumentStore, InMemoryBM25Retriever, InMemoryEmbeddingRetriever,
  OpenAIDocumentEmbedder/OpenAITextEmbedder, PromptBuilder, ChatPromptBuilder, OpenAIChatGenerator (no OpenAIGenerator), DocumentSplitter,
  DocumentCleaner, DocumentWriter, DocumentJoiner, Agent, ChatMessage. Sentence-Transformers components moved to package
  `sentence-transformers-haystack`: `haystack_integrations.components.embedders.sentence_transformers`, `haystack_integrations.components.rankers.sentence_transformers`.
- Sentence Transformers 6.3: `encode(inputs, prompt_name, prompt, batch_size, normalize_embeddings, truncate_dim, ...)`, `encode_query`, `encode_document`, `similarity`; CrossEncoder `predict`/`rank`; `SparseEncoder`; losses in `sentence_transformers.losses` (MultipleNegativesRankingLoss, MatryoshkaLoss).
- TRL 1.19 SFTConfig: `max_length` (NOT max_seq_length), `warmup_steps` (NO warmup_ratio), packing, assistant_only_loss, completion_only_loss, loss_type, chat_template_path; SFTTrainer accepts `quantization_config` and `peft_config`.
- RAGAS 0.4.4 collections: Faithfulness.ascore(user_input, response, retrieved_contexts); ContextPrecision.ascore(user_input, reference, retrieved_contexts); ContextRecall.ascore(user_input, retrieved_contexts, reference); also AnswerRelevancy, ContextRelevance, FactualCorrectness, NoiseSensitivity, ToolCallAccuracy, AgentGoalAccuracy...; `llm_factory(model, provider, client, ...)`; `embedding_factory`.
- DeepEval GEval(name, evaluation_params, criteria, evaluation_steps, rubric, model, threshold); FaithfulnessMetric(threshold, model, include_reason, penalize_ambiguous_claims...); LLMTestCaseParams exists.
- qdrant-client 1.20: `search()` REMOVED → use `query_points`; models: Prefetch, FusionQuery, Fusion, RrfQuery, Rrf, SparseVector, Document, Modifier.
- qdrant-client 1.20 local mode: scores every point exactly; payload indexes have no effect (warns); RRF score is
  1/(pos + k) with pos from 0, so `Rrf(k=61)` = textbook k = 60; default k = 2 when unset. `Modifier.IDF` on a
  sparse vector reproduces Lucene-style BM25 IDF (matched numpy BM25 to 3 decimals). `KeywordIndexParams(type=
  KeywordIndexType.KEYWORD, is_tenant=True)` exists.
- chromadb 1.5.9: `get_max_batch_size()` = 5,461 here; query distances are cosine *distance* (1 − similarity);
  `where_document={"$contains": ...}` substring filter; `configuration={"hnsw": {...}}` per collection.
- faiss 1.16: `IndexHNSWSQ(d, ScalarQuantizer.QT_8bit, M, metric)` needs `train`; `SearchParametersHNSW(sel=
  IDSelectorBitmap(...), efSearch=...)` filtered search keeps a fixed exploration budget (recall collapses for
  selective filters); `index.invlists.imbalance_factor()` exists; HNSW links ≈ 2M × 4 bytes/vector.
- granite-embedding-30m-sparse: stored bf16 — load float32 on CPU (6.2× faster); RoBERTa vocab 50,265; English;
  512 tokens. `util.mine_hard_negatives(..., cross_encoder=, range_min=, range_max=, relative_margin=,
  num_negatives=, sampling_strategy=)`.
- pinecone 10.3: `Pinecone(api_key)`, `create_index(..., spec=ServerlessSpec(...))`, `create_index_for_model`, `pc.Index(host=...)`, `pc.inference`.
- litellm Router(model_list, fallbacks, num_retries, timeout, routing_strategy, allowed_fails, cooldown_time, retry_policy, context_window_fallbacks).

**Model IDs** (keep in config; tell reader to check provider model pages):
- Anthropic: `claude-opus-5-5` (default, $4/$20 per MTok), `claude-sonnet-5-5` ($2/$10), `claude-haiku-5-5` ($0.10/$0.50), `claude-fable-5-2` (most capable, $8/$40). 1M context.
  Re-checked 2026-12-06 on the pricing page (https://platform.claude.com/docs/en/about-claude/pricing): Sonnet 5.5
  cache read $0.10/MTok; 5-minute cache write = 1.25× base input; Haiku 5.5 is $0.10/$0.50 for prompts ≤100k
  tokens and $0.50/$2.50 above 100k (long prompts cost 5× more). OpenAI `text-embedding-3-small` $0.02/MTok.
- Claude citations (verified 2026-12-06, used in §6.13/§6.18): document blocks with `citations: {"enabled": True}`;
  response text blocks carry `citations` (`char_location` for plain text with `document_index`, `document_title`,
  `start_char_index`, `end_char_index`, `cited_text`; `page_location` for PDFs; `content_block_location` for
  custom content). `search_result` blocks (`source`, `title`, `content` = list of text blocks, `citations`) can be
  returned from a tool or put in a user turn → `search_result_location` citations with `source`. Citations must be
  enabled on all or none of the documents/search results of a request; citations + structured outputs → 400.
- RAGAS 0.4.4 with Claude (used in §6.14): `from ragas.metrics.collections import Faithfulness,
  ContextPrecisionWithReference, ContextRecall`; `llm_factory(model, provider="anthropic", client=AsyncAnthropic(),
  max_tokens=4096)`; `await metric.ascore(...)` → MetricResult `.value`. The Anthropic adapter sends no
  temperature/top_p unless set (current Claude models reject them) and uses JSON mode.
- OpenAI: `gpt-6.2-astra` (flagship; docs recommend for new projects; ~$8/$40), `gpt-6.2-sol` (everyday; ~$2/$10). Older: gpt-6.1-sol, gpt-5.x. Embeddings: `text-embedding-3-small` (1536-d), `text-embedding-3-large` (3072-d).
- Open-weight examples: Qwen2.5/Qwen3 small instruct models, Llama 3.x, Gemma 3, SmolLM2; embeddings `BAAI/bge-small-en-v1.5` (384-d), `sentence-transformers/all-MiniLM-L6-v2` (384-d), `BAAI/bge-m3`; rerankers `cross-encoder/ms-marco-MiniLM-L6-v2`, `BAAI/bge-reranker-v2-m3`.

**Anthropic SDK (`anthropic`, 1.x)**: `client.messages.create(model, max_tokens, system, messages, tools)`;
`client.messages.stream(...)` → `stream.text_stream`, `stream.get_final_message()`;
structured: `client.messages.parse(..., output_format=PydanticModel)` → `response.parsed_output`, or
`output_config={"format": {"type": "json_schema", "schema": {...}}}`; strict tools `"strict": True`
(+ `additionalProperties: False`); thinking `thinking={"type": "adaptive"}`, depth via
`output_config={"effort": "low|medium|high|xhigh|max"}`; **sampling params (temperature/top_p/top_k)
rejected on current models**; **assistant prefill removed** → use structured outputs; forced
`tool_choice` any/tool → 400 on Opus 5.5/Sonnet 5.5 (use auto + strict + prompt); prompt caching
`cache_control={"type": "ephemeral"}` (verify via `usage.cache_read_input_tokens`); Batches API 50%
cost; `client.messages.count_tokens`; tool runner `@beta_tool` + `client.beta.messages.tool_runner`;
document citations `citations: {enabled: true}`; stop reasons incl. `refusal`; errors:
`anthropic.RateLimitError`, `APIStatusError`, `APIConnectionError`; SDK retries (max_retries=2) built in.

**OpenAI SDK (`openai`)**: Responses API `client.responses.create(model, input, instructions, tools)` →
`response.output_text`; structured `client.responses.parse(model, input, text_format=Model)` →
`response.output_parsed`; function tools `{"type":"function","name","description","parameters","strict":True}`;
tool call items `type=="function_call"` (`name`, `arguments`, `call_id`) → reply with
`{"type":"function_call_output","call_id","output"}`; streaming `stream=True` events
`response.output_text.delta`; embeddings `client.embeddings.create(model, input)`; Batch API 50%.
Reasoning models ignore/reject temperature — use `reasoning={"effort": ...}`.

**LangChain 1.x**: `from langchain.agents import create_agent`; `create_agent(model="provider:model", tools=[...],
system_prompt=..., response_format=Model, checkpointer=..., middleware=[...])`; `from langchain.tools import tool`;
`agent.invoke({"messages":[...]}, config={"configurable":{"thread_id":...}})` → `result["messages"][-1]`,
`result["structured_response"]`; middleware e.g. `PIIMiddleware`, `SummarizationMiddleware`,
`HumanInTheLoopMiddleware` (from `langchain.agents.middleware`).

**LangGraph 1.2.x** (+ `langgraph-checkpoint-postgres` 3.x): `StateGraph, START, END` from `langgraph.graph`;
`add_messages`; `InMemorySaver` (`langgraph.checkpoint.memory`); `PostgresSaver.from_conn_string(...)` /
`AsyncPostgresSaver` (`langgraph.checkpoint.postgres[.aio]`) + `.setup()`; `interrupt`, `Command(resume=...)`
from `langgraph.types`; `ToolNode, tools_condition` from `langgraph.prebuilt`; resume with same `thread_id`;
node re-executes from its start on resume (side effects before `interrupt()` must be idempotent);
docs now recommend `stream_events(version="v3")`; `.invoke/.stream` still valid.

**Pydantic AI V2** (stable since 2026-06-23): `Agent('openai:gpt-6.2-sol', deps_type=..., output_type=..., instructions=...)`;
`agent.run_sync(...)` / `await agent.run(...)` → `result.output`; `@agent.tool` (ctx: `RunContext[Deps]`),
`@agent.tool_plain`; `agent.run_stream(...)` + `stream_text()`; capabilities primitive new in V2.

**LlamaIndex** `llama-index-core` 0.14.x: `VectorStoreIndex, SimpleDirectoryReader, Settings, StorageContext`;
`index.as_query_engine()`, `as_retriever()`; workflows in `llama_index.core.workflow`.

**Haystack** `haystack-ai` 2.x (2.31 preparing 3.0): `Pipeline`, `Document`, components under `haystack.components.*`.

**HF Transformers v5** (stable 2026): PyTorch-only; use `dtype=` (not `torch_dtype`); `AutoTokenizer`,
`AutoModelForCausalLM`, `apply_chat_template`, `generate`. **TRL 1.x**: `SFTTrainer(model, args=SFTConfig(...),
train_dataset, peft_config=LoraConfig(...), processing_class=tok)`; SFTConfig: `max_length`, `packing`,
`assistant_only_loss`, `completion_only_loss`. **PEFT**: `LoraConfig(r, lora_alpha, lora_dropout,
target_modules="all-linear", task_type="CAUSAL_LM")`. T4 GPUs have no bf16 → fp16.

**Sentence Transformers v5**: `SentenceTransformer`, `CrossEncoder`, `SparseEncoder`; `encode_query` /
`encode_document`; `model.similarity(a, b)`; `CrossEncoder.predict/rank`.

**RAGAS 0.4.x**: `from ragas.metrics.collections import Faithfulness` (others: ContextPrecision, ContextRecall,
AnswerRelevancy — verify import names in venv); `from ragas.llms import llm_factory`;
`llm = llm_factory("model", client=AsyncOpenAI())`; `await Faithfulness(llm=llm).ascore(user_input=...,
response=..., retrieved_contexts=[...])` → `result.value`; sync `.score()`. Old `ragas.metrics` imports deprecated.

**DeepEval 4.x**: `from deepeval import evaluate, assert_test`; `from deepeval.metrics import FaithfulnessMetric,
AnswerRelevancyMetric, GEval`; `from deepeval.test_case import LLMTestCase, LLMTestCaseParams`; `deepeval test run`.

**Vector stores**: pgvector 0.8.x (HNSW/IVFFlat, iterative index scans `hnsw.iterative_scan`, operators
`<->` L2, `<=>` cosine, `<#>` neg inner product); Qdrant `client.query_points(prefetch=[...],
query=models.FusionQuery(fusion=models.Fusion.RRF))` (weighted `models.RrfQuery` needs server ≥1.17);
FAISS (`IndexFlatIP`, `IndexHNSWFlat`, `IndexIVFFlat`, `IndexIVFPQ`); Pinecone (`from pinecone import Pinecone`);
Weaviate v4 client; Chroma (`chromadb.PersistentClient`).

**Serving/infra**: vLLM (`vllm serve <model>` → OpenAI-compatible `:8000/v1`), Ollama (OpenAI-compatible
`http://localhost:11434/v1`), llama.cpp (GGUF). OpenTelemetry GenAI semantic conventions are still
**Development** status (moved to `open-telemetry/semantic-conventions-genai` in 2026) — attributes like
`gen_ai.operation.name`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`.

---

## 4. Curriculum Outline (authoritative section numbering)

### Ch1 Mathematical & ML Foundations
1.1 How Much Math Does a GenAI Engineer Need? · 1.2 Linear Algebra Essentials · 1.3 Probability & Statistics ·
1.4 Calculus for Deep Learning · 1.5 Machine Learning Fundamentals · 1.6 Neural Networks from First Principles ·
1.7 Gradient Descent & Backpropagation · 1.8 Loss Functions & Optimizers · 1.9 Embeddings & Representation Learning ·
1.10 Transformer Prerequisites Checklist · 1.11 Hands-On Labs · 1.12 Knowledge Checkpoint · 1.13 Interview Questions ·
1.14 Exercises · 1.15 References

### Ch2 Deep Learning & NLP
2.1 Neural Network Architectures & Inductive Biases · 2.2 Text as Data · 2.3 Tokenization in Depth (BPE/WordPiece/Unigram, byte-level) ·
2.4 Static Word Embeddings: Word2Vec, GloVe, FastText · 2.5 RNN, LSTM, GRU · 2.6 Seq2Seq & the Birth of Attention ·
2.7 Self-Attention · 2.8 Multi-Head Attention · 2.9 The Transformer Architecture · 2.10 Positional Encoding (sinusoidal, learned, RoPE, ALiBi) ·
2.11 Encoder-only, Decoder-only, Encoder-Decoder (BERT, GPT, T5) · 2.12 Contextual Embeddings · 2.13 Pretraining & Fine-tuning Paradigm ·
2.14 Hands-On Labs (mini-GPT from scratch) · 2.15 Checkpoint · 2.16 Interview Questions · 2.17 Exercises · 2.18 References

### Ch3 Large Language Models
3.1 From Raw Data to Deployed LLM · 3.2 GPT Architecture in Depth (RMSNorm, SwiGLU, RoPE, GQA, MoE) · 3.3 Parameters, Weights & Memory Math ·
3.4 Tokens, Context Windows & Long Context · 3.5 Logits, Softmax & Probability Distributions · 3.6 Decoding & Sampling Strategies ·
3.7 Training Objectives & Alignment (SFT, RLHF, DPO, RL for reasoning) · 3.8 Hallucinations · 3.9 KV Caching · 3.10 Quantization ·
3.11 Inference Optimization & Serving Engines · 3.12 Model Benchmarking · 3.13 Open-Weight vs Proprietary Models ·
3.14 Hands-On Labs · 3.15 Checkpoint · 3.16 Interview Questions · 3.17 Exercises · 3.18 References

### Ch4 Prompt Engineering
4.1 Prompting as Engineering · 4.2 System, Developer & User Prompts · 4.3 Zero-shot & Few-shot · 4.4 Chain-of-Thought & Reasoning Models ·
4.5 Structured Output & JSON Mode · 4.6 Tool Calling / Function Calling · 4.7 Prompt Templates & Prompt Chaining · 4.8 Prompt Injection & Jailbreaks ·
4.9 Prompt Optimization · 4.10 Prompt Evaluation · 4.11 Hands-On Labs · 4.12 Checkpoint · 4.13 Interview Questions · 4.14 Exercises · 4.15 References

### Ch5 Embeddings & Vector Databases
5.1 How Embedding Models Are Built · 5.2 Similarity Metrics (cosine, dot, Euclidean) · 5.3 Generating Embeddings in Practice ·
5.4 Dense vs Sparse (TF-IDF, BM25, SPLADE) · 5.5 Hybrid Search & Rank Fusion · 5.6 Reranking (bi-/cross-encoder, ColBERT) ·
5.7 Chunking Strategies · 5.8 Metadata Filtering · 5.9 Vector Indexing & ANN Fundamentals · 5.10 HNSW Deep Dive ·
5.11 IVF & Product Quantization · 5.12 Vector Database Landscape (pgvector, FAISS, Qdrant, Pinecone, Weaviate, Chroma) ·
5.13 Choosing a Vector Store · 5.14 Hands-On Labs · 5.15 Checkpoint · 5.16 Interview Questions · 5.17 Exercises · 5.18 References

### Ch6 Retrieval-Augmented Generation
Part A: 6.1 Why RAG · 6.2 Basic RAG Architecture · 6.3 Document Ingestion Pipelines · 6.4 Parsing PDF/DOCX/CSV/HTML ·
6.5 Normalization & Enrichment · 6.6 Chunking for RAG · 6.7 Embedding Generation & Vector Storage at Scale ·
Part B: 6.8 Retrieval Strategies (semantic/keyword/hybrid) · 6.9 Query Transformation (rewriting, multi-query, HyDE, decomposition) ·
6.10 Metadata Filtering & Self-Querying · 6.11 Reranking & Context Compression · 6.12 Context Assembly · 6.13 Grounded Generation & Citations ·
6.14 RAG Evaluation · Part C: 6.15 Parent-Child & Hierarchical Retrieval · 6.16 Multi-Hop RAG · 6.17 Graph RAG & Knowledge Graphs ·
6.18 Agentic RAG · 6.19 Corrective, Self- & Adaptive RAG · 6.20 Query Routing & Multi-Index Retrieval · 6.21 Long-Context RAG ·
6.22 Choosing a RAG Architecture · 6.23 Production Failure Modes & Debugging · 6.24 Hands-On Labs · 6.25 Checkpoint ·
6.26 Interview Questions · 6.27 Exercises · 6.28 References

### Ch7 Frameworks & Ecosystem
7.1 Landscape & When to Use No Framework · 7.2 OpenAI SDK · 7.3 Anthropic SDK · 7.4 A Thin Provider-Agnostic Layer · 7.5 LiteLLM ·
7.6 LangChain · 7.7 LangGraph (overview) · 7.8 LlamaIndex · 7.9 Haystack · 7.10 Pydantic AI · 7.11 HF Transformers · 7.12 HF Datasets ·
7.13 Sentence Transformers · 7.14 Same App, Five Ways · 7.15 Production Patterns & Anti-Patterns · 7.16 Labs · 7.17 Checkpoint ·
7.18 Interview Questions · 7.19 Exercises · 7.20 References

### Ch8 Fine-Tuning & Model Customization
8.1 Customization Spectrum · 8.2 Pretraining vs Fine-tuning vs Transfer Learning · 8.3 SFT & Instruction Tuning · 8.4 Full Fine-Tuning ·
8.5 PEFT Overview · 8.6 LoRA Deep Dive · 8.7 QLoRA · 8.8 Dataset Preparation · 8.9 Synthetic Data Generation · 8.10 Training Pipelines with HF (TRL) ·
8.11 Preference Optimization (DPO, GRPO) · 8.12 Evaluating Fine-tuned Models · 8.13 Model Merging · 8.14 Quantizing & Serving Fine-tuned Models ·
8.15 RAG vs Fine-tuning vs Both · 8.16 End-to-End Fine-Tuning Walkthrough · 8.17 Labs · 8.18 Checkpoint · 8.19 Interview Questions ·
8.20 Exercises · 8.21 References

### Ch9 AI Agents & Agentic Systems
9.1 Workflows vs Agents · 9.2 Agent Architecture · 9.3 Tools, Tool Design & MCP · 9.4 The Agent Loop from Scratch · 9.5 ReAct ·
9.6 Planning & Execution · 9.7 Reflection & Self-Correction · 9.8 Memory Management · 9.9 State Management & Checkpointing ·
9.10 LangGraph Deep Dive: Core · 9.11 LangGraph Persistence, Interrupts & HITL · 9.12 Multi-Agent Systems & Orchestration ·
9.13 Human-in-the-Loop Patterns · 9.14 Agent Evaluation · 9.15 Failure Recovery · 9.16 Agent Security & Permissions ·
9.17 Practical Agents (DB, API, documents, external services) · 9.18 Labs · 9.19 Checkpoint · 9.20 Interview Questions · 9.21 Exercises · 9.22 References

### Ch10 Multimodal Generative AI
10.1 Multimodal Foundations (ViT, CLIP, VLM architecture) · 10.2 Image Understanding with APIs · 10.3 Open VLMs Locally ·
10.4 OCR & Document Intelligence · 10.5 Speech-to-Text · 10.6 Text-to-Speech · 10.7 Audio Understanding Beyond Words ·
10.8 Voice Pipelines · 10.9 Video Understanding · 10.10 Multimodal Embeddings · 10.11 Image Generation (diffusion) ·
10.12 Multimodal RAG · 10.13 Labs · 10.14 Checkpoint · 10.15 Interview Questions · 10.16 Exercises · 10.17 References
(Audio and voice pipelines split into two sections while writing; no earlier chapter cites §10.7 or later.)

### Ch11 Production-Grade GenAI Engineering
11.1 Reference Architecture · 11.2 FastAPI LLM Services · 11.3 Async & Concurrency · 11.4 Streaming: SSE & WebSockets ·
11.5 Background Jobs & Queues · 11.6 Caching (Redis, exact, semantic, prompt caching) · 11.7 Database Design · 11.8 API Design & Versioning ·
11.9 Horizontal Scaling & Load Balancing · 11.10 Rate Limiting & Quotas · 11.11 Model Serving, Batching & GPU Utilization ·
11.12 Reliability Patterns (retries, timeouts, circuit breakers, fallbacks, idempotency) · 11.13 Error Handling & Degradation ·
11.14 Identity: API Keys, Entra ID, RBAC · 11.15 Secrets Management · 11.16 Prompt-Injection Defense, PII, Tenant Isolation, Tool Permissions ·
11.17 Cost Optimization · 11.18 Observability (logs, traces, metrics, LangSmith, OpenTelemetry) · 11.19 Labs · 11.20 Checkpoint ·
11.21 Interview Questions · 11.22 Exercises · 11.23 References

### Ch12 LLMOps, Evaluation & Deployment
12.1 LLMOps Lifecycle · 12.2 Offline vs Online Evaluation · 12.3 Golden Datasets · 12.4 Metrics · 12.5 LLM-as-a-Judge · 12.6 RAGAS ·
12.7 DeepEval · 12.8 Hallucination Detection · 12.9 Regression Testing · 12.10 Versioning & Experiment Tracking · 12.11 CI/CD ·
12.12 Docker · 12.13 Kubernetes · 12.14 AWS Deployment · 12.15 Azure Deployment · 12.16 GPU vs CPU Inference ·
12.17 Online Evaluation & Monitoring · 12.18 Dev-to-Prod Walkthrough · 12.19 Labs · 12.20 Checkpoint · 12.21 Interview Questions ·
12.22 Exercises · 12.23 References

### Ch13 Capstone & Career Launch
13.1 Capstone Brief · 13.2 Milestones & Rubric · 13.3 Portfolio Engineering · 13.4 Resume & Project Descriptions ·
13.5 Project Deep-Dive Interview Prep · 13.6 Staying Current

### Projects (each with the 17 required sections)
P1 Document Q&A RAG · P2 Enterprise Knowledge Assistant (hybrid + rerank) · P3 Agentic RAG · P4 Multi-Agent Workflow Automation ·
P5 Fine-Tuned LLM App · P6 Multimodal Document Intelligence · P7 AI API Gateway (advanced) · P8 Enterprise AI Assistant (capstone, advanced)

### Interview Preparation
README (loop structure, expectations, rubric) · 01 Python Coding & DSA · 02 Backend, Distributed Systems & SQL · 03 ML & DL ·
04 LLM Architecture & Inference (Q1–Q30) · 05 Prompting, Embeddings & RAG (Q31–Q65) · 06 Agents, Fine-Tuning & Evaluation (Q66–Q95) ·
07 Production, Troubleshooting, Cost & Latency (Q96–Q120) · 08 AI System Design Framework · System_Design/SD01–SD10

### Roadmap week → chapter map (26 weeks)
(as written in 00_Course_Roadmap.md, 2026-12-09) W1–2 Ch1 · W3–4 Ch2 · W5–6 Ch3 · W7 Ch4 · W8 Ch5 (+P1 data) ·
W9–11 Ch6 + P1 · W12 Ch7 · W13 P2 · W14–15 Ch8 (+P5 start) · W16 P5 · W17–19 Ch9 (+P3 W18–19) · W20–21 Ch10
(+P8 M0 W21) · W22–23 Ch11 + P7 · W24 Ch12 pass 1 + P8 M1 · W25 Ch12 shipping + P8 M2 (capstone week) ·
W26 Ch13 + interview sprint · extension W27 P8 M3 · W28 M4 · W29 M5–M6 · W30 elective P4/P6 · W31 depth pass
