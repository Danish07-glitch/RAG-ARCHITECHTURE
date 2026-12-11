"""The single source of truth for which Markdown files make up the course, and in what order.

Imported by build_pdf.py and the checking tools. Standard library only, so the checkers can run in
any Python environment (including your lab environment).
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (part title, glob patterns relative to ROOT, include section headings in the PDF table of contents)
PARTS: list[tuple[str, list[str], bool]] = [
    ("Front Matter", ["README.md", "00_Course_Roadmap.md"], False),
    ("Part I — Foundations", [
        "01_Math_and_ML_Foundations.md", "02_Deep_Learning_and_NLP.md", "03_Large_Language_Models.md",
        "04_Prompt_Engineering.md", "05_Embeddings_and_Vector_Databases.md"], True),
    ("Part II — Building GenAI Systems", [
        "06_Retrieval_Augmented_Generation.md", "07_Frameworks_and_Ecosystem.md",
        "08_Fine_Tuning_and_Customization.md", "09_AI_Agents_and_Agentic_Systems.md",
        "10_Multimodal_Generative_AI.md"], True),
    ("Part III — Production Engineering", [
        "11_Production_GenAI_Engineering.md", "12_LLMOps_Evaluation_and_Deployment.md",
        "13_Capstone_and_Career_Launch.md"], True),
    ("Part IV — Portfolio Projects", ["Projects/README.md", "Projects/P[0-9]_*.md"], False),
    ("Part V — Interview Preparation", [
        "Interview_Preparation/README.md", "Interview_Preparation/0[0-9]_*.md",
        "Interview_Preparation/System_Design/SD[0-9][0-9]_*.md"], False),
    ("Appendices", ["Glossary.md", "Resources/README.md", "Resources/Papers.md"], False),
]


def _selected(rel: str, only: list[str] | None) -> bool:
    return not only or any(Path(rel).match(o) or rel == o for o in only)


def course_files(only: list[str] | None = None) -> list[Path]:
    """All course Markdown files in book order, optionally filtered by `only` (paths or globs)."""
    files: list[Path] = []
    for _, patterns, _ in PARTS:
        for pattern in patterns:
            for path in sorted(ROOT.glob(pattern)):
                if _selected(path.relative_to(ROOT).as_posix(), only) and path not in files:
                    files.append(path)
    return files


def fenced_blocks(text: str) -> list[tuple[str, int, int, str]]:
    """Return (info string, opening-line index, closing-line index, content) for each fenced block.

    A small CommonMark-style scanner: fences of three or more backticks or tildes, indented by at most
    three spaces, closed by a fence of the same character that is at least as long.
    """
    lines = text.splitlines()
    blocks, i = [], 0
    while i < len(lines):
        stripped = lines[i].lstrip(" ")
        indent = len(lines[i]) - len(stripped)
        if indent <= 3 and stripped[:3] in ("```", "~~~"):
            ch = stripped[0]
            n = len(stripped) - len(stripped.lstrip(ch))
            info = stripped[n:].strip()
            j = i + 1
            while j < len(lines):
                close = lines[j].lstrip(" ")
                if (len(lines[j]) - len(close)) <= 3 and close.startswith(ch * n) and not close.strip(ch).strip():
                    break
                j += 1
            # CommonMark: remove up to `indent` leading spaces from content lines (fences inside lists)
            body = [ln[min(indent, len(ln) - len(ln.lstrip(" "))):] for ln in lines[i + 1:j]]
            blocks.append((info, i, j, "\n".join(body) + "\n"))
            i = j + 1
        else:
            i += 1
    return blocks
