#!/usr/bin/env python3
"""Check the links in the course Markdown.

* Local links (relative paths to other files in this repository) must point to an existing file.
* With ``--external``, every unique http(s) URL is requested (HEAD, falling back to GET).
  2xx and 3xx responses pass. 401/403/429 are reported as *restricted* rather than broken, because
  many sites refuse automated clients; check those few by hand.

Usage
-----
    python tools/check_links.py                    # local links only (offline, instant)
    python tools/check_links.py --external         # also check external URLs (needs network)
    python tools/check_links.py --external --only 02_Deep_Learning_and_NLP.md

Exit code: 0 if no broken links were found, 1 otherwise.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote, urlparse

from markdown_it import MarkdownIt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from course_manifest import PARTS, ROOT  # noqa: E402

USER_AGENT = "Mozilla/5.0 (compatible; course-link-checker/1.0)"
RESTRICTED = {401, 403, 429}


def course_files(only: list[str] | None) -> list[Path]:
    files: list[Path] = []
    for _, patterns, _ in PARTS:
        for pattern in patterns:
            for path in sorted(ROOT.glob(pattern)):
                rel = path.relative_to(ROOT).as_posix()
                if not only or any(Path(rel).match(o) or rel == o for o in only):
                    files.append(path)
    for extra in ("Diagrams/README.md",):
        p = ROOT / extra
        if p.exists() and not only:
            files.append(p)
    return files


def links_in(path: Path) -> list[tuple[str, int]]:
    md = MarkdownIt("commonmark", {"linkify": True}).enable("linkify")
    out = []
    for tok in md.parse(path.read_text(encoding="utf-8")):
        if tok.type != "inline" or not tok.children:
            continue
        line = (tok.map[0] + 1) if tok.map else 0
        for child in tok.children:
            if child.type == "link_open":
                href = child.attrGet("href")
                if href:
                    out.append((str(href), line))
    return out


def check_local(src: Path, href: str) -> bool:
    target = unquote(href.split("#", 1)[0])
    if not target:                       # pure in-page anchor
        return True
    return (src.parent / target).resolve().exists()


def check_external(url: str, timeout: float) -> tuple[str, int | str]:
    import requests                       # imported lazily: only needed with --external

    headers = {"User-Agent": USER_AGENT}
    try:
        r = requests.head(url, allow_redirects=True, timeout=timeout, headers=headers)
        if r.status_code in (405, 501) or r.status_code >= 400:
            r = requests.get(url, allow_redirects=True, timeout=timeout, headers=headers, stream=True)
            r.close()
        return url, r.status_code
    except requests.RequestException as e:
        return url, type(e).__name__


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--external", action="store_true", help="also request every external URL")
    ap.add_argument("--only", nargs="*", help="restrict to these files (paths relative to the repo root)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=20.0)
    args = ap.parse_args()

    broken = 0
    external: dict[str, list[str]] = {}
    for src in course_files(args.only):
        rel = src.relative_to(ROOT).as_posix()
        for href, line in links_in(src):
            scheme = urlparse(href).scheme
            if scheme in ("http", "https"):
                external.setdefault(href, []).append(f"{rel}:{line}")
            elif scheme in ("", "file"):
                if not check_local(src, href):
                    broken += 1
                    print(f"BROKEN local  {rel}:{line}  {href}")

    if args.external:
        print(f"Checking {len(external)} unique external URLs ...")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(lambda u: check_external(u, args.timeout), sorted(external)))
        for url, status in results:
            where = external[url][0]
            if isinstance(status, int) and status < 400:
                continue
            if status in RESTRICTED:
                print(f"RESTRICTED {status}  {where}  {url}")
            else:
                broken += 1
                print(f"BROKEN {status}  {where}  {url}")

    print(f"\n{'No broken links found' if broken == 0 else f'{broken} broken link(s)'}"
          f" ({len(external)} unique external URLs{' checked' if args.external else ' not checked'}).")
    return 1 if broken else 0


if __name__ == "__main__":
    raise SystemExit(main())
