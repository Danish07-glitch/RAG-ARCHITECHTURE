#!/usr/bin/env python3
"""Syntax-check every Python code block in the course, and optionally check that its imports resolve.

Usage
-----
    python tools/check_code_blocks.py               # syntax check only (fast)
    python tools/check_code_blocks.py --imports     # also check that imported packages are installed
    python tools/check_code_blocks.py --only 02_Deep_Learning_and_NLP.md

Standard library only. Run the ``--imports`` check with the interpreter of your *lab* environment
(the one with torch, transformers, langgraph, ...), because it asks that interpreter whether each
imported top-level module can be found.

A block can opt out with a second word in its info string: a fence opened with "python nocheck".
Use this only for deliberately partial snippets. Exit code: 0 if everything passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from course_manifest import ROOT, course_files, fenced_blocks  # noqa: E402

PY_LANGS = {"python", "py", "python3"}
# Modules written by the learner in earlier labs or inside the projects, not installable packages.
LOCAL_MODULES = {"eval_stats", "bpe", "mini_gpt", "app", "src", "tests", "config", "settings",
                 "trec_prompts", "ticket_chain", "extract_service",          # Chapter 4 listings
                 "scifact", "bm25", "chunkers",                              # Chapter 5 listings
                 "rag", "hotpot", "cleaning", "parsers", "embed_job",        # Chapter 6 listings
                 "kb", "providers", "app_haystack", "app_llamaindex",       # Chapter 7 listings
                 "app_pydantic_ai",
                 "trec", "sft_lora", "nf4",                                  # Chapter 8 listings
                 "shop", "agent_loop", "react_vs_native",                    # Chapter 9 listings
                 "speech", "clipkit", "claude_vision",                       # Chapter 10 listings
                 "svc", "minimal_app",                                       # Chapter 11 listings
                 "classify",                                                 # Chapter 12 listings
                 "docqa", "kb", "arag", "gateway", "assistant", "evals",     # Projects/ packages
                 "intent", "docint",                                         # P5, P6 packages
                 *(f"c{i:02d}_{name}" for i, name in enumerate(               # Interview file 01
                     ["dedupe", "top_k", "rrf", "chunk", "merge_spans", "overlap", "ttl_cache",
                      "token_bucket", "merge_shards", "json_stream", "stop_filter", "waves", "wer",
                      "bpe", "top_p", "beam", "bounded_retries", "micro_batcher"], start=1)),
                 "seed",                                                     # Interview file 02
                 "mc1_cross_entropy", "mc2_logistic_regression", "mc3_attention", "mc4_auc",
                 "mc5_kmeans", "mc6_eval_stats"}                             # Interview file 03


def top_level_imports(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--imports", action="store_true", help="also verify that imported modules are installed")
    ap.add_argument("--only", nargs="*", help="restrict to these files (paths or globs relative to the repo root)")
    args = ap.parse_args()

    files = course_files(args.only)
    n_blocks, failures = 0, 0
    missing: dict[str, list[str]] = {}
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        for info, open_idx, _, code in fenced_blocks(path.read_text(encoding="utf-8")):
            words = info.split()
            if not words or words[0].lower() not in PY_LANGS or "nocheck" in words[1:]:
                continue
            n_blocks += 1
            try:
                tree = ast.parse(code)
            except SyntaxError as e:
                failures += 1
                print(f"SYNTAX  {rel}:{open_idx + 1 + (e.lineno or 0)}: {e.msg}")
                continue
            if args.imports:
                for mod in sorted(top_level_imports(tree) - LOCAL_MODULES):
                    if mod in sys.stdlib_module_names:
                        continue
                    if importlib.util.find_spec(mod) is None:
                        missing.setdefault(mod, []).append(f"{rel}:{open_idx + 1}")

    for mod, places in sorted(missing.items()):
        failures += 1
        shown = ", ".join(places[:3]) + (f" (+{len(places) - 3} more)" if len(places) > 3 else "")
        print(f"IMPORT  '{mod}' is not installed for {sys.executable}; used at {shown}")

    print(f"\nChecked {n_blocks} Python blocks in {len(files)} files: "
          f"{'all OK' if failures == 0 else f'{failures} problem(s)'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
