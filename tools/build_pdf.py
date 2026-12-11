#!/usr/bin/env python3
"""Compile the course Markdown files into a single PDF textbook.

Pipeline
--------
1. Markdown -> HTML with markdown-it-py (CommonMark + tables + LaTeX math) and Pygments highlighting.
2. Post-processing: GitHub-style callouts, figure captions, cross-file link rewriting, heading demotion
   under "Part" pages, and a generated table of contents.
3. A headless Chromium-based browser (Playwright driving the installed Microsoft Edge or Google Chrome)
   renders Mermaid diagrams and KaTeX math, then prints to PDF with bookmarks (document outline).
4. A second print pass fills in the table-of-contents page numbers read back from the PDF outline.

Usage
-----
    python tools/build_pdf.py                       # full book -> GenAI_Engineering_Course.pdf
    python tools/build_pdf.py --only 01_Math_and_ML_Foundations.md --out test.pdf --keep-html
    python tools/build_pdf.py --browser chrome      # use Google Chrome instead of Edge

Exit code is non-zero if any Mermaid diagram or math expression fails to render.
"""
from __future__ import annotations

import argparse
import html
import os
import re
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from markdown_it import MarkdownIt
from mdit_py_plugins.anchors import anchors_plugin
from mdit_py_plugins.dollarmath import dollarmath_plugin
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import TextLexer, get_lexer_by_name
from pygments.util import ClassNotFound

sys.path.insert(0, str(Path(__file__).resolve().parent))
from course_manifest import PARTS, ROOT  # noqa: E402  (single source of truth for the book's files)

TOOLS = Path(__file__).resolve().parent
VENDOR = TOOLS / "vendor"

BOOK_TITLE = "Generative AI Engineering"
BOOK_SUBTITLE = "From Software Engineer to Production GenAI Engineer"
EDITION = "December 2026 Edition"

MERMAID_URL = "https://cdn.jsdelivr.net/npm/mermaid@11.12.0/dist/mermaid.min.js"
KATEX_VERSION = "0.16.22"
KATEX_BASE = f"https://cdn.jsdelivr.net/npm/katex@{KATEX_VERSION}/dist/"

CALLOUTS = {
    "NOTE": "Note", "TIP": "Tip", "IMPORTANT": "Important",
    "WARNING": "Warning", "CAUTION": "Caution",
}

FORMATTER = HtmlFormatter(style="friendly", cssclass="highlight")


# --------------------------------------------------------------------------------------------
# Vendored front-end libraries (downloaded once into tools/vendor/)
# --------------------------------------------------------------------------------------------
def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "course-pdf-builder/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())


def ensure_vendor() -> None:
    """Download Mermaid and KaTeX (CSS, JS and woff2 fonts) if they are not cached yet."""
    mermaid = VENDOR / "mermaid.min.js"
    if not mermaid.exists():
        print("  downloading mermaid ...")
        _download(MERMAID_URL, mermaid)
    katex_dir = VENDOR / "katex"
    css = katex_dir / "katex.min.css"
    if not css.exists():
        print("  downloading KaTeX ...")
        _download(KATEX_BASE + "katex.min.css", css)
        _download(KATEX_BASE + "katex.min.js", katex_dir / "katex.min.js")
        fonts = sorted(set(re.findall(r"url\((fonts/[^)]+?\.woff2)\)", css.read_text(encoding="utf-8"))))
        for font in fonts:
            _download(KATEX_BASE + font, katex_dir / font)


# --------------------------------------------------------------------------------------------
# Markdown -> HTML
# --------------------------------------------------------------------------------------------
def github_slug(text: str) -> str:
    """Approximate GitHub's heading-anchor algorithm so in-repo links work in both places."""
    s = text.strip().lower()
    s = re.sub(r"[^\w\- ]", "", s)
    return s.replace(" ", "-")


def file_slug(rel: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "-", rel.lower().removesuffix(".md")).strip("-")


@dataclass
class Doc:
    rel: str                     # path relative to ROOT, posix style
    slug: str
    part_index: int
    include_sections: bool
    html: str = ""
    headings: list[tuple[int, str, str]] = field(default_factory=list)   # (level, id, text)


def render_fence(self, tokens, idx, options, env):  # noqa: ANN001 - markdown-it renderer signature
    token = tokens[idx]
    info = token.info.strip().split()[0] if token.info.strip() else ""
    code = token.content
    if info == "mermaid":
        src = html.escape(env.get("rel", ""))
        return f'<div class="diagram"><pre class="mermaid" data-src="{src}">{html.escape(code)}</pre></div>\n'
    try:
        lexer = get_lexer_by_name(info) if info else TextLexer()
    except ClassNotFound:
        lexer = TextLexer()
    body = highlight(code, lexer, FORMATTER)
    label = f'<div class="code-lang">{html.escape(info)}</div>' if info and info != "text" else ""
    return f'<div class="codeblock">{label}{body}</div>\n'


def make_markdown(doc: Doc) -> MarkdownIt:
    seen: dict[str, int] = {}

    def slug_func(title: str) -> str:
        base = github_slug(title)
        n = seen.get(base, 0)
        seen[base] = n + 1
        unique = base if n == 0 else f"{base}-{n}"
        return f"{doc.slug}--{unique}"

    md = MarkdownIt("commonmark", {"html": True, "typographer": False, "linkify": True})
    md.enable(["table", "strikethrough", "linkify"])
    md.use(dollarmath_plugin, allow_digits=False)
    md.use(anchors_plugin, min_level=1, max_level=6, slug_func=slug_func)
    md.add_render_rule("fence", render_fence)
    return md


CALLOUT_RE = re.compile(r"<blockquote>\s*<p>\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*")
STUDY_PLAIN_RE = re.compile(r"<blockquote>\s*<p><strong>In plain words\.</strong>\s*")
STUDY_TAKEAWAYS_RE = re.compile(r"<blockquote>\s*<p><strong>Key takeaways</strong></p>")
CAPTION_RE = re.compile(r"<p><em>((?:Figure|Table)\s[^<]*(?:<[^/][^>]*>[^<]*</[^>]+>[^<]*)*)</em></p>")
ANCHOR_RE = re.compile(r'<a href="([^"]*)">(.*?)</a>', re.S)
HEADING_RE = re.compile(r'<h([1-6]) id="([^"]+)">(.*?)</h\1>', re.S)


def postprocess(doc: Doc, raw: str, slug_map: dict[str, str]) -> str:
    out = raw

    # GitHub alerts -> styled callouts
    def callout(m: re.Match) -> str:
        kind = m.group(1)
        return (f'<blockquote class="callout callout-{kind.lower()}">'
                f'<p class="callout-title">{CALLOUTS[kind]}</p><p>')
    out = CALLOUT_RE.sub(callout, out)
    out = out.replace("<p></p>", "")

    # Study aids (Ch6+): "> **In plain words.** ..." and "> **Key takeaways**" blockquotes
    out = STUDY_PLAIN_RE.sub('<blockquote class="callout callout-plain">'
                             '<p class="callout-title">In plain words</p><p>', out)
    out = STUDY_TAKEAWAYS_RE.sub('<blockquote class="callout callout-takeaways">'
                                 '<p class="callout-title">Key takeaways</p>', out)

    # <details> are printed expanded
    out = out.replace("<details>", '<details open="">')

    # Figure captions
    out = CAPTION_RE.sub(r'<p class="caption">\1</p>', out)

    # Links between Markdown files become in-document anchors
    src_dir = (ROOT / doc.rel).parent

    def link(m: re.Match) -> str:
        href, text = m.group(1), m.group(2)
        if href.startswith(("http://", "https://", "mailto:")):
            return f'<a class="ext" href="{href}">{text}</a>'
        if href.startswith("#"):
            return f'<a href="#{doc.slug}--{href[1:]}">{text}</a>'
        path, _, frag = href.partition("#")
        try:
            rel = (src_dir / path).resolve().relative_to(ROOT).as_posix()
        except ValueError:
            return text
        if rel in slug_map:
            target = slug_map[rel]
            return f'<a href="#{target}--{frag}">{text}</a>' if frag else f'<a href="#{target}">{text}</a>'
        return f'<span class="local-ref" title="{html.escape(rel)}">{text}</span>'
    out = ANCHOR_RE.sub(link, out)

    # Demote headings one level so each Part page is the top-level bookmark
    def demote(m: re.Match) -> str:
        level = min(int(m.group(1)) + 1, 6)
        return f'<h{level} id="{m.group(2)}">{m.group(3)}</h{level}>'
    out = HEADING_RE.sub(demote, out)
    return out


def strip_tags(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


def collect_docs(only: list[str] | None) -> list[Doc]:
    docs: list[Doc] = []
    for p_idx, (_, patterns, sections) in enumerate(PARTS):
        for pattern in patterns:
            for path in sorted(ROOT.glob(pattern)):
                rel = path.relative_to(ROOT).as_posix()
                if only and not any(Path(rel).match(o) or rel == o for o in only):
                    continue
                docs.append(Doc(rel=rel, slug=file_slug(rel), part_index=p_idx, include_sections=sections))
    return docs


def build_toc(docs: list[Doc]) -> str:
    lines = ['<nav class="toc"><div class="toc-title">Contents</div>']
    current_part = None
    for doc in docs:
        if doc.part_index != current_part:
            current_part = doc.part_index
            pid = f"part-{doc.part_index}"
            lines.append(f'<div class="toc-entry toc-part"><a href="#{pid}"><span class="t">'
                         f'{html.escape(PARTS[doc.part_index][0])}</span><span class="dots"></span>'
                         f'<span class="pg" data-for="{pid}"></span></a></div>')
        for level, hid, text in doc.headings:
            if level == 2 or (doc.include_sections and level == 3):
                cls = "toc-chapter" if level == 2 else "toc-section"
                lines.append(f'<div class="toc-entry {cls}"><a href="#{hid}"><span class="t">'
                             f'{html.escape(text)}</span><span class="dots"></span>'
                             f'<span class="pg" data-for="{hid}"></span></a></div>')
    lines.append("</nav>")
    return "\n".join(lines)


def build_html(docs: list[Doc]) -> str:
    slug_map = {d.rel: d.slug for d in docs}
    for doc in docs:
        text = (ROOT / doc.rel).read_text(encoding="utf-8")
        md = make_markdown(doc)
        raw = md.render(text, {"rel": doc.rel})
        doc.html = postprocess(doc, raw, slug_map)
        doc.headings = [(int(lv), hid, strip_tags(t)) for lv, hid, t in HEADING_RE.findall(doc.html)]

    body: list[str] = []
    current_part = None
    for doc in docs:
        if doc.part_index != current_part:
            current_part = doc.part_index
            title = PARTS[doc.part_index][0]
            label, _, name = title.partition(" — ")
            # A part without a separate name ("Front Matter") shows its label once, as the name.
            label_html = f'<span class="part-label">{html.escape(label)}</span>' if name else ""
            body.append(f'<section class="part-page"><h1 id="part-{doc.part_index}" class="part-h1">'
                        f'{label_html}<span class="part-name">{html.escape(name or label)}</span></h1></section>')
        body.append(f'<section class="doc" id="{doc.slug}">{doc.html}</section>')

    css = (TOOLS / "pdf_style.css").read_text(encoding="utf-8")
    pyg_css = FORMATTER.get_style_defs(".highlight")
    katex_css = (VENDOR / "katex" / "katex.min.css").as_uri()
    katex_js = (VENDOR / "katex" / "katex.min.js").as_uri()
    mermaid_js = (VENDOR / "mermaid.min.js").as_uri()

    cover = f"""
<section class="cover">
  <div class="cover-band"></div>
  <div class="cover-content">
    <div class="cover-kicker">A 26-Week Engineering Course</div>
    <div class="cover-title">{BOOK_TITLE}</div>
    <div class="cover-subtitle">{BOOK_SUBTITLE}</div>
    <div class="cover-topics">LLM Internals · Retrieval-Augmented Generation · Agents · Fine-Tuning ·
      Multimodal · Production Architecture · LLMOps · System Design · Interviews</div>
    <div class="cover-stats">12 levels · 8 portfolio projects · 10 system design exercises ·
      120 GenAI interview questions · 26-week roadmap</div>
    <div class="cover-edition">{EDITION} · Compiled {date.today().isoformat()}</div>
  </div>
</section>"""

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>{BOOK_TITLE}</title>
<link rel="stylesheet" href="{katex_css}">
<style>{css}
{pyg_css}</style>
<script src="{katex_js}"></script>
<script src="{mermaid_js}"></script>
</head><body>
{cover}
{build_toc(docs)}
{''.join(body)}
<script>
window.__renderDone = false; window.__mermaidErrors = []; window.__mathErrors = [];
(async () => {{
  document.querySelectorAll('.math.inline, .math.block').forEach(el => {{
    const tex = el.textContent;
    try {{ katex.render(tex, el, {{displayMode: el.classList.contains('block'), throwOnError: true}}); }}
    catch (e) {{ window.__mathErrors.push(tex.slice(0, 120) + ' :: ' + String(e).slice(0, 160)); el.classList.add('math-error'); }}
  }});
  mermaid.initialize({{startOnLoad: false, theme: 'default', securityLevel: 'loose',
    fontFamily: '"Segoe UI", Arial, sans-serif', flowchart: {{htmlLabels: true, useMaxWidth: true}},
    sequence: {{useMaxWidth: true}}, xyChart: {{width: 720, height: 330}},
    themeVariables: {{fontSize: '14px', xyChart: {{plotColorPalette: '#1f6f8b, #d4880f, #cf222e, #8250df, #1a7f37'}}}} }});
  const nodes = Array.from(document.querySelectorAll('pre.mermaid'));
  for (let i = 0; i < nodes.length; i++) {{
    const el = nodes[i];
    const src = el.textContent;
    try {{
      const {{ svg }} = await mermaid.render('mmd' + i, src);
      const holder = document.createElement('div');
      holder.className = 'mermaid-rendered';
      holder.innerHTML = svg;
      el.replaceWith(holder);
    }} catch (e) {{
      window.__mermaidErrors.push({{index: i, file: el.dataset.src, error: String(e).slice(0, 300), head: src.slice(0, 160)}});
      el.classList.add('mermaid-error');
      const stray = document.getElementById('dmmd' + i); if (stray) stray.remove();
    }}
  }}
  window.__renderDone = true;
}})();
</script>
</body></html>"""


# --------------------------------------------------------------------------------------------
# PDF rendering
# --------------------------------------------------------------------------------------------
HEADER = (f'<div style="font-family:Segoe UI,Arial;font-size:7.5px;color:#8a8f98;width:100%;'
          f'padding:0 16mm;display:flex;justify-content:space-between;">'
          f'<span>{BOOK_TITLE}</span><span>{EDITION}</span></div>')
FOOTER = ('<div style="font-family:Segoe UI,Arial;font-size:8px;color:#8a8f98;width:100%;text-align:center;">'
          '<span class="pageNumber"></span></div>')


def outline_pages(pdf_path: Path) -> list[tuple[int, str, int]]:
    """Return (depth, title, 1-based page) for every bookmark, in document order."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    result: list[tuple[int, str, int]] = []

    def walk(items, depth):
        for item in items:
            if isinstance(item, list):
                walk(item, depth + 1)
            else:
                try:
                    page = reader.get_destination_page_number(item) + 1
                except Exception:  # noqa: BLE001
                    continue
                result.append((depth, " ".join(str(item.title).split()), page))
    walk(reader.outline, 0)
    return result


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s).lower()


def page_number_map(docs: list[Doc], outline: list[tuple[int, str, int]]) -> dict[str, int]:
    """Match TOC targets to PDF bookmarks by outline depth and normalized title.

    Chromium sometimes repeats a heading's text inside its bookmark title (e.g. "NormsNorms"), and
    CSS text-transform changes case, so matching uses whitespace-free, lower-cased containment,
    constrained to the expected outline depth and to document order.
    """
    targets: list[tuple[str, int, str]] = []          # (heading id, outline depth, normalized title)
    current_part = None
    for doc in docs:
        if doc.part_index != current_part:
            current_part = doc.part_index
            title = PARTS[doc.part_index][0]
            label, _, name = title.partition(" — ")
            targets.append((f"part-{doc.part_index}", 0, _norm(label + name)))
        for level, hid, text in doc.headings:
            if level == 2 or (doc.include_sections and level == 3):
                targets.append((hid, level - 1, _norm(text)))
    mapping: dict[str, int] = {}
    pos = 0
    for hid, depth, title in targets:
        for j in range(pos, len(outline)):
            o_depth, o_title, o_page = outline[j]
            if o_depth == depth and title and title in _norm(o_title):
                mapping[hid] = o_page
                pos = j + 1
                break
    return mapping


def render_pdf(html_path: Path, out_path: Path, browser: str) -> int:
    from playwright.sync_api import sync_playwright

    pdf_opts = dict(format="A4", print_background=True, display_header_footer=True,
                    header_template=HEADER, footer_template=FOOTER, outline=True, tagged=True,
                    margin={"top": "17mm", "bottom": "16mm", "left": "15mm", "right": "15mm"})
    problems = 0
    with sync_playwright() as p:
        channel = None if browser == "chromium" else ("msedge" if browser == "edge" else "chrome")
        launched = p.chromium.launch(channel=channel) if channel else p.chromium.launch()
        page = launched.new_page()
        t0 = time.time()
        page.goto(html_path.as_uri(), wait_until="load", timeout=600_000)
        page.wait_for_function("window.__renderDone === true", timeout=1_800_000, polling=500)
        merr = page.evaluate("window.__mermaidErrors")
        xerr = page.evaluate("window.__mathErrors")
        n_diagrams = page.evaluate("document.querySelectorAll('.mermaid-rendered').length")
        print(f"  rendered {n_diagrams} diagrams in {time.time() - t0:.1f}s")
        for e in merr:
            problems += 1
            print(f"  [MERMAID ERROR] {e['file']} #{e['index']}: {e['error']}\n      starts: {e['head']!r}")
        for e in xerr:
            problems += 1
            print(f"  [MATH ERROR] {e}")

        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "pass1.pdf"
            page.pdf(path=str(first), **pdf_opts)
            outline = outline_pages(first)
            mapping = page_number_map(_DOCS, outline)
            print(f"  outline entries: {len(outline)}; TOC entries numbered: {len(mapping)}")
            page.evaluate("""(m) => { for (const [id, pg] of Object.entries(m)) {
                const el = document.querySelector(`.pg[data-for="${id}"]`); if (el) el.textContent = pg; } }""",
                          mapping)
            page.pdf(path=str(out_path), **pdf_opts)
        launched.close()

    try:
        _set_metadata(out_path)
    except PermissionError:                  # Windows: a PDF viewer holds the file open
        problems += 1
        print(f"  [NOT FINISHED] {out_path.name} is open in another program (a PDF viewer?); its text is"
              " complete, but the metadata and part bookmarks were not set. Close it and build again.")
    return problems


def _set_metadata(path: Path) -> None:
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter(clone_from=PdfReader(str(path)))
    writer.add_metadata({"/Title": f"{BOOK_TITLE}: {BOOK_SUBTITLE}", "/Subject": "Generative AI engineering course",
                         "/Keywords": "LLM, RAG, agents, fine-tuning, LLMOps, system design"})
    writer.page_mode = "/UseOutlines"
    _name_part_bookmarks(writer)
    with open(path, "wb") as fh:
        writer.write(fh)


def _name_part_bookmarks(writer) -> None:
    """Give the top-level bookmarks the parts' titles.

    Chromium names a bookmark after the heading's laid-out text, so a part page's two block spans
    run together ("PART IFoundations"); aria-label and hidden separators are ignored.
    """
    from pypdf.generic import NameObject, TextStringObject

    titles = {_norm(title.replace(" — ", "")): title for title, _, _ in PARTS}
    outlines = writer.root_object.get("/Outlines")
    node = outlines.get_object().get("/First") if outlines is not None else None
    while node is not None:
        item = node.get_object()
        title = titles.get(_norm(str(item.get("/Title", ""))))
        if title:
            item[NameObject("/Title")] = TextStringObject(title)
        node = item.get("/Next")


_DOCS: list[Doc] = []


def main() -> int:
    global _DOCS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="GenAI_Engineering_Course.pdf")
    ap.add_argument("--only", nargs="*", help="Build only these files (paths or glob patterns)")
    ap.add_argument("--keep-html", action="store_true", help="Also write the intermediate HTML")
    ap.add_argument("--browser", choices=["edge", "chrome", "chromium"], default="edge")
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    print("Preparing vendored libraries ...")
    ensure_vendor()
    _DOCS = collect_docs(args.only)
    if not _DOCS:
        print("No input files found.")
        return 1
    print(f"Rendering {len(_DOCS)} Markdown files ...")
    page_html = build_html(_DOCS)

    out_path = (ROOT / args.out).resolve()
    if args.keep_html:
        html_path = out_path.with_suffix(".html")
    else:
        fd, tmp_name = tempfile.mkstemp(suffix=".html")
        os.close(fd)                     # Windows cannot delete a file whose descriptor is still open
        html_path = Path(tmp_name)
    html_path.write_text(page_html, encoding="utf-8")
    print("Printing PDF ...")
    problems = render_pdf(html_path, out_path, args.browser)
    if not args.keep_html:
        html_path.unlink(missing_ok=True)
    from pypdf import PdfReader
    n_pages = len(PdfReader(str(out_path)).pages)
    print(f"Wrote {out_path} ({n_pages} pages, {out_path.stat().st_size / 1e6:.1f} MB)")
    if problems:
        print(f"{problems} rendering problem(s) found - see messages above.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
