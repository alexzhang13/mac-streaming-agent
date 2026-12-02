"""A simulated desktop for the computer-use demo: Notion, a browser, and a terminal.

Everything is local and in-process, so the agent's only network traffic is its LLM calls:
  - Notion: an in-memory workspace of markdown pages (seeded from real project results).
  - Browser: offline search over a small simulated web (`web_corpus.json`) plus the project
    wiki as an "intranet", ranked with SQLite FTS5 bm25.
  - Terminal: Python in `core.sandbox.SandboxedRepl` (kernel sandbox, no network, 128 MB cap).

`observe()` gives the agent a compact text screen; `snapshot()` gives the renderer a full one.
"""

from __future__ import annotations

import copy
import json
import re
import sqlite3
import sys
import sysconfig
import time
from dataclasses import dataclass, field
from pathlib import Path

from core.sandbox.repl import SandboxedRepl

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

SEED_PAGES = {
    "Project brief": (
        "📌",
        """# Project brief
Goal: an always-on, fully local agent on an Apple Silicon MacBook that runs on spare compute and
never slows the user's foreground work. It watches activity, keeps notes, and sometimes notifies.

## Constraints
- No interference with foreground apps (latency, memory, thermals).
- Fully private: activity data stays on the machine.
- Unified memory is shared with every other app (this Mac: 24 GB, often swapping).

## Open questions (pick from here)
1. How should the background token budget react to contention (AIMD? PI control? fixed tiers)?
2. Which KV eviction keeps the most useful facts under a 16K budget (sliding window, sinks, heavy hitters)?
3. How much does Q8 vs Q4 KV quantization cost in accuracy, and do outlier channels matter?
4. When should a proactive notification fire? (ProAgentBench: tool-free trigger beat full tool loop)
5. Which signal warns earliest about memory pressure (swap-out rate, compressor, pressure level)?
6. How to skip redundant screen captures cheaply (dHash gate, text diff)?
""",
    ),
    "Experiment log": (
        "🧪",
        """# Experiment log
One entry per experiment: question, method, result, next step.

## E0 · Streaming-suite ablation on Qwen3.5-4B (prior work)
- Question: does the memory folder + Python REPL help once the 16K window overflows?
- Result: EMemBench accuracy 28.8% (KV only) → 49.2% (+memory) → 72.9% (+memory +REPL).
- Result: ProAgentBench F1 0.674 KV-only vs 0.474 full tool loop (tool loop over-abstains).
- Next: a cheap tool-free trigger classifier, with tools only after a positive trigger.

## E1 · Ring-FA v4 Metal kernel (prior work)
- Result: 16K Q8 attention 2.52 ms vs 3.59 ms stock MLX (1.42×), flat KV memory.
- Next: measure end-to-end decode once the 4B run is approved.
""",
    ),
    "Ideas backlog": (
        "💡",
        """# Ideas backlog
- [ ] Simulate AIMD vs fixed budget for background tokens under a bursty foreground load.
- [ ] Eviction under a fixed KV budget: sinks+window vs heavy hitters ranked by *causal* cumulative attention, scored on what *future* queries attend to (not on the ranking weights themselves).
- [ ] Measure int8 vs int4 group-quantization error on keys with outlier channels.
- [ ] Hysteresis thresholds for the pause/resume policy.
- [ ] Notification timing on real data (desktop_events.csv): how often does LLM use start right after a natural breakpoint (app switch, idle gap)? Which breakpoint rule catches the most onsets per interruption?
- [ ] Earliest memory-pressure warning: in a toy compressor/swap model, how much lead time does swap-out rate give over the pressure level?
- [ ] Screenshot dedupe: dHash Hamming threshold vs missed small text edits on synthetic 64x64 "screens".
""",
    ),
}


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower().replace("the ", "")))


def _md_lines(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit].rstrip() + " …[truncated]"


@dataclass
class Page:
    title: str
    icon: str
    body: str
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)


class Notion:
    def __init__(self):
        self.pages: dict[str, Page] = {t: Page(t, icon, body) for t, (icon, body) in SEED_PAGES.items()}
        self.current = "Experiment log"
        self.last_edit: tuple[str, str] | None = None  # (page, appended text) for the renderer

    def _find(self, title: str) -> Page | None:
        if title in self.pages:
            return self.pages[title]
        low = title.strip().lower()
        for t, p in self.pages.items():
            if t.lower() == low or low in t.lower():
                return p
        return None

    def list(self) -> str:
        return "\n".join(f"- {p.icon} {t} ({len(p.body)} chars)" for t, p in self.pages.items())

    def open(self, title: str) -> str:
        p = self._find(title)
        if not p:
            return f"No page named {title!r}. Pages:\n{self.list()}"
        self.current = p.title
        return _md_lines(p.body, 3500)

    def create(self, title: str, body: str = "", icon: str = "📝") -> str:
        title = title.strip()[:80] or "Untitled"
        if self._find(title) and self._find(title).title == title:
            return f"Page {title!r} exists; use notion_append."
        self.pages[title] = Page(title, icon, f"# {title}\n{body.strip()}\n")
        self.current = title
        self.last_edit = (title, body)
        return f"Created page {title!r}."

    def append(self, title: str, text: str) -> str:
        p = self._find(title)
        if not p:
            return self.create(title, text)
        have = [set(_norm(l[6:]).split()) for l in p.body.splitlines() if l.startswith(("- [ ]", "- [x]"))]

        def dup(words: set) -> bool:  # near-duplicate of an existing item (word Jaccard >= 0.5)
            return any(len(words & h) / max(1, len(words | h)) >= 0.5 for h in have)

        kept, dropped = [], 0
        for line in text.strip().splitlines():
            if line.startswith(("- [ ]", "- [x]")):
                words = set(_norm(line[6:]).split())
                if dup(words):
                    dropped += 1
                    continue
                have.append(words)
            kept.append(line)
        text = "\n".join(kept).strip()
        if not text:
            return f"Nothing new: all {dropped} item(s) are already on {p.title!r}."
        p.body = p.body.rstrip() + "\n" + ("" if text.startswith("- [") else "\n") + text + "\n"
        p.updated = time.time()
        self.current = p.title
        self.last_edit = (p.title, text)
        return f"Appended {len(text)} chars to {p.title!r}." + (f" Skipped {dropped} duplicate item(s)." if dropped else "")

    def replace_section(self, title: str, eid: str, text: str) -> str:
        """Replace the '## {eid} ...' section of a page with a corrected version."""
        p = self.pages[title]
        m = re.search(rf"^## {eid}\b.*?(?=^## |\Z)", p.body, flags=re.M | re.S)
        if not m:
            return self.append(title, text)
        p.body = p.body[: m.start()] + text.strip() + "\n\n" + p.body[m.end():].lstrip("\n")
        p.updated = time.time()
        self.current, self.last_edit = title, (title, text)
        return f"Replaced {eid} in {title!r} with the corrected entry."

    def check(self, title: str, item: str) -> str:
        """Tick a backlog checkbox whose text contains `item`."""
        p = self._find(title)
        if not p:
            return f"No page named {title!r}."
        want = set(_norm(item).split())
        best, score = None, 0.0
        for line in p.body.splitlines():
            if line.startswith("- [ ]"):
                words = set(_norm(line[6:]).split())
                j = len(want & words) / max(1, len(want | words))
                if j > score:
                    best, score = line, j
        if best is None or score < 0.3:
            open_items = [l[6:] for l in p.body.splitlines() if l.startswith("- [ ]")]
            return "No unchecked item matched. Open items: " + " | ".join(open_items)
        p.body = p.body.replace(best, best.replace("- [ ]", "- [x]", 1), 1)
        self.current = p.title
        return f"Checked: {best[6:]}"


class Browser:
    def __init__(self, include_wiki: bool = True):
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE VIRTUAL TABLE docs USING fts5(url UNINDEXED, title, text, tokenize='porter')")
        docs = json.loads((HERE / "web_corpus.json").read_text())
        if include_wiki:
            for p in sorted((REPO / "wiki").rglob("*.md")):
                text = re.sub(r"^---.*?---\s*", "", p.read_text(errors="ignore"), flags=re.S)
                title = next((l[2:] for l in text.splitlines() if l.startswith("# ")), p.stem)
                docs.append({"url": f"intranet://wiki/{p.relative_to(REPO / 'wiki')}", "title": f"[wiki] {title}", "text": text})
        self.db.executemany("INSERT INTO docs VALUES (?,?,?)", [(d["url"], d["title"], d["text"]) for d in docs])
        self.n_docs = len(docs)
        self.url = "about:blank"
        self.view: dict = {"kind": "blank"}

    def search(self, query: str, k: int = 5) -> str:
        terms = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 1]
        if not terms:
            return "Empty query."
        q = " OR ".join(f'"{t}"' for t in terms)
        rows = self.db.execute(
            "SELECT url, title, snippet(docs, 2, '', '', ' … ', 24) FROM docs WHERE docs MATCH ? ORDER BY bm25(docs, 0, 3.0, 1.0) LIMIT ?",
            (q, k),
        ).fetchall()
        self.url = f"search://?q={query}"
        self.view = {"kind": "results", "query": query, "results": [{"url": u, "title": t, "snippet": s} for u, t, s in rows]}
        if not rows:
            return "No results."
        return "\n".join(f"{i+1}. {t}\n   {u}\n   {' '.join(s.split())}" for i, (u, t, s) in enumerate(rows))

    def open(self, url: str) -> str:
        row = self.db.execute("SELECT url, title, text FROM docs WHERE url = ?", (url.strip(),)).fetchone()
        if not row:
            row = self.db.execute("SELECT url, title, text FROM docs WHERE url LIKE ?", (f"%{url.strip()[-40:]}%",)).fetchone()
        if not row:
            return f"404: {url} (open a URL from search results)"
        self.url = row[0]
        self.view = {"kind": "page", "url": row[0], "title": row[1], "text": row[2][:2400]}
        return f"{row[1]}\n{_md_lines(row[2], 1800)}"


DATASET_README = """Files in data/ (read with open('data/...') or numpy/csv):
- desktop_events.csv: real desktop activity of 5 volunteers from ProAgentBench (HF qv9n2xk7m1z8pt4/ProAgentBench),
  {n} events in time order. Columns: participant, seq, start_ts (unix s), duration_s, app, is_llm_event (1 when the
  user was using an LLM assistant). Useful for: when users seek help, app-switch rates, idle gaps, notification timing.
"""


def prepare_datasets(folder: Path) -> str:
    """Write a compact CSV of real desktop events for the sandbox; return a README (or '' if unavailable)."""
    src = REPO / "experiments/benchmarks/data/proagentbench/stream_200.json"
    if not src.exists():
        return ""
    data_dir = folder / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    sessions = json.loads(src.read_text())["sessions"]
    rows = ["participant,seq,start_ts,duration_s,app,is_llm_event"]
    for pid, events in sessions.items():
        for e in events:
            app = re.sub(r"[,\s]+", "_", str(e.get("app", "")))[:40]
            rows.append(f"{pid},{e['seq_idx']},{e['start_ts']:.1f},{e['duration_s']},{app},{int(bool(e['is_llm_event']))}")
    (data_dir / "desktop_events.csv").write_text("\n".join(rows) + "\n")
    readme = DATASET_README.format(n=len(rows) - 1)
    (data_dir / "README.txt").write_text(readme)
    return readme


class Terminal:
    def __init__(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        self.datasets = prepare_datasets(folder)
        site = sysconfig.get_paths()["purelib"]
        self.prelude = (f"import sys, os\nif {site!r} not in sys.path: sys.path.append({site!r})\n"
                        f"os.chdir({str(folder.resolve())!r})\n")
        self.repl = SandboxedRepl(folder, extra_read_only=(sys.prefix,), timeout_s=20.0, memory_limit_bytes=128 << 20)
        self.history: list[tuple[str, str]] = []

    def run(self, code: str) -> str:
        if not code.strip():
            return "error: no code received. Put the code in a ```python block right after the JSON."
        self.repl.run(self.prelude)
        out = self.repl.run(code)
        out = _md_lines(out, 1500)
        self.history.append((code, out))
        return out

    def reset(self):
        """Stop the worker between cycles so its memory goes back to the OS."""
        self.repl.close()

    def close(self):
        self.repl.close()


class Desktop:
    APPS = ("Notion", "Browser", "Terminal")

    def __init__(self, workdir: Path):
        self.notion = Notion()
        self.browser = Browser()
        self.terminal = Terminal(workdir / "sandbox")
        self.focus = "Notion"

    # ---- actions -------------------------------------------------------------------------
    def act(self, name: str, args: dict) -> str:
        a = {k: (v if isinstance(v, str) else json.dumps(v)) if k != "k" else v for k, v in (args or {}).items()}
        try:
            if name == "notion_list":
                self.focus = "Notion"
                return self.notion.list()
            if name == "notion_open":
                self.focus = "Notion"
                return self.notion.open(a.get("page") or a.get("title", ""))
            if name == "notion_create":
                self.focus = "Notion"
                return self.notion.create(a.get("title", ""), a.get("text") or a.get("body", ""))
            if name == "notion_append":
                self.focus = "Notion"
                return self.notion.append(a.get("page") or a.get("title", "Experiment log"), a.get("text", ""))
            if name == "notion_check":
                self.focus = "Notion"
                return self.notion.check(a.get("page", "Ideas backlog"), a.get("item", ""))
            if name == "search":
                self.focus = "Browser"
                return self.browser.search(a.get("query", ""))
            if name == "open_url":
                self.focus = "Browser"
                return self.browser.open(a.get("url", ""))
            if name == "run_python":
                self.focus = "Terminal"
                return self.terminal.run(a.get("code", ""))
        except Exception as e:  # environment errors go back to the agent as text
            return f"error: {type(e).__name__}: {e}"
        return f"Unknown action {name!r}."

    # ---- observations --------------------------------------------------------------------
    def observe(self) -> str:
        """Compact 'screen' for the agent: which app is focused and a short view of it."""
        n = self.notion
        lines = [f"[screen] focused app: {self.focus} | Notion page: {n.current} | browser: {self.browser.url}"]
        lines.append("Notion pages: " + ", ".join(n.pages))
        return "\n".join(lines)

    def snapshot(self) -> dict:
        n = self.notion
        page = n.pages.get(n.current)
        return {
            "focus": self.focus,
            "notion": {
                "pages": [{"title": t, "icon": p.icon} for t, p in n.pages.items()],
                "current": n.current,
                "body": page.body if page else "",
                "last_edit": n.last_edit[1][:1500] if n.last_edit and n.last_edit[0] == n.current else "",
                "log_body": n.pages["Experiment log"].body,
            },
            "browser": copy.deepcopy(self.browser.view),
            "terminal": [{"code": c[-1500:], "out": o[-900:]} for c, o in self.terminal.history[-2:]],
        }

    def export_notes(self) -> dict[str, str]:
        return {t: p.body for t, p in self.notion.pages.items()}

    def close(self):
        self.terminal.close()
