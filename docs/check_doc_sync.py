#!/usr/bin/env python
"""Keep docs/doc_map.yaml honest and surface documentation drift.

Pure-core functions (testable without git) + a thin CLI.  The map is the
canonical subsystem -> {doc, code anchors, verified-at commit} table; this
tool validates it, checks file:symbol anchors against the source, reports
which docs have code changed under them since they were verified, and can
re-stamp the verified-at commit (--bless).  It also checks the pages
themselves (--pages: this part alone, without git): links, references to
sections by number, indexes, sizes.
"""
from __future__ import annotations

import argparse
import functools
import pathlib
import re
import subprocess
import sys

import yaml


def load_map(path) -> dict:
    """Parse doc_map.yaml into {subsystem: {doc, code, verified_at}}."""
    data = yaml.safe_load(pathlib.Path(path).read_text()) or {}
    return data


def _split_anchor(entry: str):
    """'path.py:Symbol' -> ('path.py', 'Symbol'); 'path.py' -> (path, None)."""
    if ":" in entry:
        path, sym = entry.split(":", 1)
        return path, sym
    return entry, None


def validate_structure(doc_map: dict, root: pathlib.Path) -> list[str]:
    """Return a list of problems: missing doc files or missing code paths."""
    problems = []
    for name, entry in doc_map.items():
        doc = entry.get("doc")
        if not doc or not (root / doc).exists():
            problems.append(f"[{name}] doc not found: {doc!r}")
        # Every entry must carry a verified_at: without it find_drift cannot
        # key the git query, so drift goes silently undetected (this is how a
        # dropped stamp once slipped through unnoticed).
        if not entry.get("verified_at"):
            problems.append(f"[{name}] missing verified_at")
        for code in entry.get("code", []):
            path, _sym = _split_anchor(code)
            if not (root / path).exists():
                problems.append(f"[{name}] code path not found: {path!r}")
    return problems


def check_anchors(doc_map: dict, root: pathlib.Path) -> list[str]:
    """Return problems for file:symbol anchors whose symbol is not defined."""
    problems = []
    for name, entry in doc_map.items():
        for code in entry.get("code", []):
            path, sym = _split_anchor(code)
            if sym is None:
                continue
            f = root / path
            if not f.exists():
                continue  # missing path already reported by validate_structure
            text = f.read_text()
            # match `def sym(` / `async def sym(` / `class sym(` / `class sym:`
            pat = rf"^[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+{re.escape(sym)}\b"
            if not re.search(pat, text, re.MULTILINE):
                problems.append(
                    f"[{name}] anchor symbol not found: {sym!r} in {path}")
    return problems


#: A page is at most this long (bytes): a reader takes it whole into its context.
MAX_PAGE = 40_000
#: The entry file of a skill is read for every task of that skill.
MAX_SKILL = 18_000
#: Longer pages that are still to be split: their length may only shrink.
OVERSIZE = {
    "docs/architecture.md": 57_000,
    "docs/configuration.md": 327_000,
    "docs/dev/backends.md": 58_000,
    "docs/dev/config.md": 46_000,
    "docs/dev/engine.md": 245_000,
    "docs/dev/integrators.md": 45_000,
    "docs/dev/numerics.md": 81_000,
    "docs/dev/tracking.md": 94_000,
    "docs/healpix.md": 45_000,
    "docs/interpolation.md": 49_000,
    "docs/oil.md": 57_000,
    "docs/performance.md": 45_000,
    ".claude/skills/kelp-config/SKILL.md": 71_000,
    ".claude/skills/kelp-config/references/statistics.md": 57_000,
    ".claude/skills/kelp-experiment/SKILL.md": 39_000,
    ".claude/skills/kelp-experiment/references/campaign-templates.md": 42_000,
    ".claude/skills/kelp-run/SKILL.md": 59_000,
    "docs/surface_drift.md": 48_000,
}
_LINK = re.compile(r"\[(?P<text>[^\]\n]*)\]\((?P<to>[^)\s]+)\)")
_NAME = re.compile(r"`(?P<to>[\w./-]+\.md)`|(?<![\w/`.])(?<!\]\()(?P<bare>docs/[\w./-]+\.md)")
_REFS = r"(?:\)?[,:]?\s+(?:\(see )?(?P<refs>§§?\d+(?:\.\d+)*[a-z]?(?:(?:, and |, | and | to |–)§\d+(?:\.\d+)*[a-z]?)*))"
_NUMBER = re.compile(r"\d+(?:\.\d+)*[a-z]?")
_HEADING = re.compile(r"^#{2,4} §?(\d+(?:\.\d+)*[a-z]?)(?:\.|:)?\s", re.MULTILINE)


def _prose(text: str) -> str:
    """The text without its code blocks (their lines stay, empty)."""
    return re.sub(r"^```.*?^```", lambda m: "\n" * m[0].count("\n"), text,
                  flags=re.MULTILINE | re.DOTALL)


def page_files(root: pathlib.Path) -> list:
    """The Markdown pages that are checked."""
    out = [root / n for n in ("README.md", "CLAUDE.md", "AGENTS.md", "utils/README.md")]
    out += sorted((root / "docs").rglob("*.md")) + sorted((root / ".claude/skills").rglob("*.md"))
    return [p for p in out if p.exists()]


def check_links(root: pathlib.Path) -> list[str]:
    """Links and file names in code marks that lead nowhere, and references ``<page> §N`` to a
    section that the page does not have."""
    problems, sections = [], {}

    def has(page, number):
        if page not in sections:
            sections[page] = set(_HEADING.findall(page.read_text()))
        return not sections[page] or number in sections[page]

    for page in page_files(root):
        text, name = _prose(page.read_text()), page.relative_to(root)
        found = []
        for m in _LINK.finditer(text):
            to = m["to"].split("#")[0]
            if to and not re.match(r"[a-z]+:", to):
                found.append((m, page.parent / to, to))
        for m in _NAME.finditer(text):
            to = m["to"] or m["bare"]
            near = [d / to for d in (page.parent, root / "docs", root) if (d / to).exists()]
            if near or to.startswith("docs/"):
                found.append((m, near[0] if near else root / to, to))
        spans = [(m.start(), max(m.end(), (after or m).end())) for m, _target, _to in found
                 for after in [re.compile(_REFS).match(text, m.end())]]
        rest = list(text)
        for a, b in spans:
            rest[a:b] = [c if c == "\n" else " " for c in rest[a:b]]
        for m in re.finditer(r"(?<![\w.])(?<!CF )(?<!CF \()(?<!RFC \d{4} )§§?(\d+(?:\.\d+)?[a-z]?)(?!\.?\d)",
                             "".join(rest)):
            if page.is_relative_to(root / "docs") and not has(page, m[1]):
                line = text.count("\n", 0, m.start()) + 1
                problems.append(f"{name}:{line}: the page has no section {m[1]}")
        for m, target, to in found:
            line = text.count("\n", 0, m.start()) + 1
            if not target.exists():
                problems.append(f"{name}:{line}: {to} does not exist")
                continue
            after = re.compile(_REFS).match(text, m.end())
            refs = _NUMBER.findall(after["refs"]) if after else []
            if "text" in m.re.groupindex and m["text"].startswith("§"):
                refs += _NUMBER.findall(m["text"])
            if target.suffix == ".md":
                problems += [f"{name}:{line}: {to} has no section {n}" for n in refs
                             if not has(target, n)]
    return problems


def _too_long(root: pathlib.Path, page: pathlib.Path) -> list[str]:
    name = page.relative_to(root).as_posix()
    limit = OVERSIZE.get(name, MAX_SKILL if page.name == "SKILL.md" else MAX_PAGE)
    size = len(page.read_bytes())
    return [f"{name}: {size} bytes, more than {limit}: split it"] if size > limit else []


def check_pages(root: pathlib.Path, doc_map: dict) -> list[str]:
    """Pages of a guide (``docs/<topic>/``) that its index ``docs/<topic>.md`` does not link, pages
    without an entry in the map, pages that are too long, and skill pages that nothing links."""
    problems, mapped = [], {e.get("doc") for e in doc_map.values()}
    for page in sorted((root / "docs").rglob("*.md")):
        name = page.relative_to(root).as_posix()
        if name not in mapped and page.name != "README.md":
            problems.append(f"{name}: no entry in docs/doc_map.yaml")
        folder = page.parent
        index = folder.with_suffix(".md")
        if index.exists() and f"({folder.name}/{page.name})" not in index.read_text():
            problems.append(f"{name}: not in the index {index.relative_to(root)}")
        problems += _too_long(root, page)
    for page in sorted((root / ".claude/skills").rglob("*.md")):
        problems += _too_long(root, page)
        if page.parent.name == "references":
            others = [q for q in page.parent.parent.rglob("*.md") if q != page]
            if not any(re.search(rf"\]\((?:references/)?{re.escape(page.name)}\)", q.read_text())
                       for q in others):
                problems.append(f"{page.relative_to(root).as_posix()}: no page of the skill links it")
    return problems


class Drift:
    """One (subsystem, code-path) that changed since verified_at."""
    def __init__(self, subsystem, path, commits):
        self.subsystem = subsystem
        self.path = path
        self.commits = commits

    def __repr__(self):
        return f"Drift({self.subsystem!r}, {self.path!r}, n={len(self.commits)})"


def commits_since(path: str, ref: str, root: pathlib.Path = None) -> list[str]:
    """Git commits touching `path` after `ref` (oneline), newest first."""
    cmd = ["git", "log", "--oneline", f"{ref}..HEAD", "--", path]
    out = subprocess.run(cmd, cwd=str(root) if root else None,
                         capture_output=True, text=True)
    if out.returncode != 0:
        return []
    return [ln for ln in out.stdout.splitlines() if ln.strip()]


_git_commits_since = commits_since


def _history(root=None):
    """``commits_since`` for many paths: git is asked once per stamp, not once per path."""
    @functools.lru_cache(maxsize=None)
    def changes(ref):
        out = subprocess.run(["git", "log", "--name-only", "--format=%x00%h %s", f"{ref}..HEAD"],
                             cwd=str(root) if root else None, capture_output=True, text=True)
        rows = []
        for commit in out.stdout.split("\0")[1:] if out.returncode == 0 else []:
            title, *files = [ln for ln in commit.splitlines() if ln.strip()]
            rows.append((title, files))
        return rows

    def since(path, ref):
        return [title for title, files in changes(ref)
                if any(f == path or f.startswith(path.rstrip("/") + "/") for f in files)]
    return since


def ref_resolves(ref: str, root=None) -> bool:
    """True when `ref` names a commit in this repository.

    A stamp from another history (a fresh-history clone, a squashed export)
    makes ``git log ref..HEAD`` fail, and `commits_since` then reports no
    drift — silently verifying nothing.  `run_report` uses this to say so.
    """
    out = subprocess.run(["git", "rev-parse", "--verify", "--quiet",
                          f"{ref}^{{commit}}"],
                         cwd=str(root) if root else None,
                         capture_output=True, text=True)
    return out.returncode == 0


def find_drift(doc_map: dict, commits_since=None, root=None) -> list:
    """Drift reports for every code path changed since its subsystem's
    verified_at.  The git query runs in ``root`` (the current directory when
    None); ``commits_since(path, ref)`` is injectable for testing."""
    if commits_since is None:
        commits_since = _history(root)
    reports = []
    for name, entry in doc_map.items():
        ref = entry.get("verified_at")
        for code in entry.get("code", []):
            path, _sym = _split_anchor(code)
            changed = commits_since(path, ref)
            if changed:
                reports.append(Drift(name, path, changed))
    return reports


def bless(doc_map: dict, subsystem: str, head: str) -> dict:
    """Return a copy of doc_map with subsystem's verified_at set to head."""
    if subsystem not in doc_map:
        raise KeyError(subsystem)
    import copy
    out = copy.deepcopy(doc_map)
    out[subsystem]["verified_at"] = head
    return out


def run_report(map_path, root, commits_since=None) -> int:
    """Validate + anchor-check + drift-report.  Returns nonzero if any
    structural/anchor problem OR drift is found.  The drift query runs in
    ``root`` (it ran in the current directory and reported 'in sync' from
    anywhere outside the repository root — audit 2026-10-04)."""
    root = pathlib.Path(root)
    doc_map = load_map(map_path)
    problems = (validate_structure(doc_map, root) + check_anchors(doc_map, root)
                + check_links(root) + check_pages(root, doc_map))
    for p in problems:
        print(f"PROBLEM {p}")
    stamps = {e.get("verified_at") for e in doc_map.values() if e.get("verified_at")}
    # "HEAD" resolves but ``git log HEAD..HEAD`` is always empty, so a HEAD
    # stamp can never report drift either.
    unverifiable = sorted(r for r in stamps
                          if r == "HEAD" or not ref_resolves(r, root))
    if unverifiable:
        print(f"NOTE   {len(unverifiable)} verified_at stamp(s) cannot be checked "
              f"here ({', '.join(unverifiable)}): a stamp from another history, or "
              "the literal 'HEAD' — drift is NOT verified for the subsystems "
              "carrying them.")
    all_unverifiable = bool(stamps) and len(unverifiable) == len(stamps)
    drift = find_drift(doc_map, commits_since=commits_since, root=root)
    for d in drift:
        print(f"DRIFT  [{d.subsystem}] {d.path} changed in "
              f"{len(d.commits)} commit(s) since verified_at:")
        for c in d.commits:
            print(f"         {c}")
    if not problems and not drift:
        if all_unverifiable:
            print(f"OK  structure + anchors valid; drift NOT checked "
                  f"({len(stamps)}/{len(stamps)} stamps unresolvable here)")
        else:
            print("OK  all docs in sync, anchors resolve, structure valid")
        return 0
    return 1


def run_bless(map_path, subsystem, root=None) -> int:
    """Stamp the repository's HEAD into one subsystem's verified_at,
    rewrite map."""
    map_path = pathlib.Path(map_path)
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          cwd=str(root) if root else None,
                          capture_output=True, text=True,
                          check=True).stdout.strip()
    doc_map = load_map(map_path)
    out = bless(doc_map, subsystem, head)
    map_path.write_text(yaml.safe_dump(out, sort_keys=True,
                                       default_flow_style=False))
    print(f"blessed [{subsystem}] -> verified_at={head}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="doc_map sync checker")
    here = pathlib.Path(__file__).resolve().parent
    ap.add_argument("--map", default=str(here / "doc_map.yaml"))
    ap.add_argument("--root", default=str(here.parent),
                    help="repo root (default: parent of docs/)")
    ap.add_argument("--bless", metavar="SUBSYSTEM",
                    help="stamp current HEAD into this subsystem's verified_at")
    ap.add_argument("--pages", action="store_true",
                    help="only the pages: links, sections, indexes, sizes (no git)")
    args = ap.parse_args(argv)
    if args.pages:
        root = pathlib.Path(args.root)
        problems = check_links(root) + check_pages(root, load_map(args.map))
        print("\n".join(problems) or "OK  links, sections, indexes and sizes of the pages")
        return 1 if problems else 0
    if args.bless:
        return run_bless(args.map, args.bless, root=args.root)
    return run_report(args.map, args.root)


if __name__ == "__main__":
    sys.exit(main())
