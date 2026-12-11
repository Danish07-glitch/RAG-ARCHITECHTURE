#!/usr/bin/env python3
"""Extract every Mermaid diagram in the course into Diagrams/ as standalone .mmd files.

Each diagram is matched to the figure caption that follows it ("*Figure 2.7 — ...*"), written to
Diagrams/<source-file-stem>/figure_<id>.mmd, and listed in Diagrams/README.md. The .mmd files open
directly in the Mermaid Live Editor (https://mermaid.live), in VS Code with a Mermaid extension, or
with the Mermaid CLI (`mmdc -i file.mmd -o file.svg`).

Usage
-----
    python tools/extract_diagrams.py

Only files this script generated (``*.mmd`` under Diagrams/ and Diagrams/README.md) are replaced.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

from markdown_it import MarkdownIt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from course_manifest import PARTS, ROOT  # noqa: E402

OUT = ROOT / "Diagrams"
CAPTION_RE = re.compile(r"^\*Figure\s+([A-Z]{0,3}\.?\d+(?:\.\d+)?)\s+[—-]\s+(.*)\*$", re.S)


@dataclass
class Diagram:
    source: str        # repo-relative Markdown path
    line: int          # 1-based line of the opening fence
    code: str
    fig_id: str | None
    caption: str


def caption_after(lines: list[str], start: int) -> tuple[str | None, str]:
    """Return (figure id, caption text) from the paragraph that starts after line index `start`."""
    i = start
    while i < len(lines) and not lines[i].strip():
        i += 1
    para = []
    while i < len(lines) and lines[i].strip():
        para.append(lines[i].strip())
        i += 1
    m = CAPTION_RE.match(" ".join(para))
    if not m:
        return None, ""
    caption = re.sub(r"\s+", " ", m.group(2)).strip()
    return m.group(1), caption


def diagrams_in(path: Path) -> list[Diagram]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    found = []
    for tok in MarkdownIt("commonmark").parse(text):
        if tok.type == "fence" and tok.info.strip().split()[:1] == ["mermaid"] and tok.map:
            fig_id, caption = caption_after(lines, tok.map[1])
            found.append(Diagram(source=path.relative_to(ROOT).as_posix(), line=tok.map[0] + 1,
                                 code=tok.content, fig_id=fig_id, caption=caption))
    return found


def main() -> int:
    sources: list[Path] = []
    for _, patterns, _ in PARTS:
        for pattern in patterns:
            sources.extend(sorted(ROOT.glob(pattern)))

    OUT.mkdir(exist_ok=True)
    for stale in OUT.rglob("*.mmd"):          # only our own generated files
        stale.unlink()

    rows, uncaptioned = [], 0
    for src in sources:
        for n, d in enumerate(diagrams_in(src), start=1):
            stem = Path(d.source).with_suffix("").as_posix().replace("/", "__")
            name = f"figure_{d.fig_id}" if d.fig_id else f"diagram_{n:02d}"
            if not d.fig_id:
                uncaptioned += 1
                print(f"warning: no figure caption after the diagram at {d.source}:{d.line}")
            target = OUT / stem / f"{name}.mmd"
            target.parent.mkdir(parents=True, exist_ok=True)
            header = f"%% {('Figure ' + d.fig_id) if d.fig_id else name} — {d.caption or 'no caption'}\n"
            header += f"%% Source: {d.source} (line {d.line})\n"
            target.write_text(header + d.code, encoding="utf-8")
            rel_target = target.relative_to(OUT).as_posix()
            caption = d.caption.replace("|", "\\|")
            rows.append(f"| {d.fig_id or '—'} | {caption or '*(no caption)*'} | "
                        f"[{d.source}](../{d.source}) | [{rel_target}]({rel_target}) |")

    readme = [
        "# Diagram Library",
        "",
        "Every Mermaid diagram in the course, extracted by `python tools/extract_diagrams.py`.",
        "Do not edit these files by hand: edit the diagram in its source chapter and re-run the script.",
        "",
        "Open a `.mmd` file in the [Mermaid Live Editor](https://mermaid.live), in VS Code with a Mermaid",
        "extension, or render it with the Mermaid CLI: `mmdc -i figure_2.7.mmd -o figure_2.7.svg`.",
        "",
        f"**{len(rows)} diagrams.**",
        "",
        "| Figure | Caption | Source | File |",
        "|--------|---------|--------|------|",
        *rows,
        "",
    ]
    (OUT / "README.md").write_text("\n".join(readme), encoding="utf-8")
    print(f"Wrote {len(rows)} diagrams to {OUT} ({uncaptioned} without a caption)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
