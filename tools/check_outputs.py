"""check_outputs.py — run a chapter's Python listings and compare their output with the book.

Each ```python block that is followed by a ```text block labelled "Expected output" is executed
and its stdout compared line by line (trailing whitespace ignored). A label containing "continuing"
runs the listing in the namespace of the previous one (for listings that reuse a loaded model).
Blocks labelled "Output from our run" are executed but reported as INFO, because they contain
timings or hardware-dependent sampling. Blocks without an output label are not executed.

Usage (with the lab environment, which has torch/transformers installed):
    python tools/check_outputs.py 03_Large_Language_Models.md [--skip SUBSTRING ...] [--block N ...]
Run it from a scratch directory if listings write files; downloads go to the Hugging Face cache.
"""
import argparse
import contextlib
import difflib
import io
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from course_manifest import ROOT, fenced_blocks  # noqa: E402


def listings(md: Path) -> list[dict]:
    """Pair each python block with the labelled text block that follows it."""
    text = md.read_text(encoding="utf-8")
    lines = text.splitlines()
    blocks = fenced_blocks(text)
    pairs = []
    for k, (info, start, end, body) in enumerate(blocks):
        if info.split()[:1] != ["python"]:
            continue
        nxt = blocks[k + 1] if k + 1 < len(blocks) else None
        label = ""
        expected = None
        if nxt and nxt[0].split()[:1] == ["text"]:
            between = " ".join(lines[end + 1:nxt[1]]).strip()
            if "Expected output" in between or "Output from our run" in between:
                label, expected = between, nxt[3]
        pairs.append({"index": len(pairs) + 1, "line": start + 1, "code": body, "label": label,
                      "expected": expected})
    return pairs


def normalize(s: str) -> list[str]:
    out = [ln.rstrip() for ln in s.strip("\n").splitlines()]
    while out and not out[-1]:
        out.pop()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("markdown")
    ap.add_argument("--skip", nargs="*", default=[], help="skip listings whose code contains any of these strings")
    ap.add_argument("--block", nargs="*", type=int, default=[], help="run only these listing numbers")
    args = ap.parse_args()
    sys.path.insert(0, str(Path.cwd()))          # listings may import lab modules (eval_stats, mini_gpt)
    md = Path(args.markdown)
    md = md if md.is_absolute() else ROOT / md
    failures = 0
    namespace: dict = {}
    for item in listings(md):
        tag = f"#{item['index']:02d} (line {item['line']})"
        if item["expected"] is None:
            continue
        continuing = "continuing" in item["label"]
        if args.block and item["index"] not in args.block:
            continue
        if any(s in item["code"] for s in args.skip):
            print(f"SKIP  {tag}")
            continue
        if not continuing:
            namespace = {"__name__": "__main__"}
        buf = io.StringIO()
        t0 = time.perf_counter()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(item["code"], f"{md.name}:{item['line']}", "exec"), namespace)
        except Exception:
            failures += 1
            print(f"ERROR {tag}\n{traceback.format_exc()}")
            continue
        got, want = normalize(buf.getvalue()), normalize(item["expected"])
        strict = "Expected output" in item["label"]
        status = "OK   " if got == want else ("FAIL " if strict else "INFO ")
        print(f"{status} {tag} [{time.perf_counter() - t0:.0f}s]")
        if got != want:
            failures += strict
            for d in difflib.unified_diff(want, got, "book", "actual", lineterm="", n=0):
                print("      " + d)
    print(f"\n{failures} failing listing(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
