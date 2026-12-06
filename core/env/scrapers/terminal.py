"""Terminal scraper: iTerm2, Terminal.app, Ghostty, Warp, Kitty."""

from __future__ import annotations

import re

from core.env.scrapers.base import BaseScraper, ScrapeContext, ScrapeResult, clean_ocr_lines, run_cmd
from core.env.scrapers.registry import register_scraper


@register_scraper
class TerminalScraper(BaseScraper):
    name = "terminal"
    priority = 50
    bundle_ids = (
        "com.googlecode.iterm2",
        "com.apple.Terminal",
        "com.mitchellh.ghostty",
        "dev.warp.Warp-Stable",
        "net.kovidgoyal.kitty",
    )
    app_names = ("iTerm", "iTerm2", "Terminal", "Ghostty", "Warp", "kitty")

    def scrape(self, ctx: ScrapeContext) -> ScrapeResult:
        win = ctx.window
        title = win.title.strip()
        structured: dict[str, object] = {"terminal": win.app_name, "session_title": title}
        sources = ["window_title"]

        # Inspect child processes of the terminal without needing Automation/AX permissions
        proc_info = self._inspect_terminal_children(win.pid)
        if proc_info:
            structured.update(proc_info)
            sources.append("proc_tree")

        raw_text, text_src = ctx.best_raw_text
        if text_src != "metadata_only":
            sources.append(text_src)

        cleaned = clean_ocr_lines(raw_text, max_chars=ctx.budget.max_text_chars)
        key_part = str(structured.get("command") or title or "shell")[:80]
        context_key = f"{win.app_name}::{key_part}"

        return ScrapeResult(
            scraper_name=self.name,
            context_key=context_key,
            extraction_method="+".join(sources),
            text=cleaned,
            structured=structured,
        )

    @staticmethod
    def _inspect_terminal_children(terminal_pid: int) -> dict[str, object]:
        if terminal_pid <= 0:
            return {}
        ps_out = run_cmd(["ps", "-eo", "pid=,ppid=,comm=,args="], timeout_s=0.35)
        if not ps_out:
            return {}

        children_by_ppid: dict[int, list[tuple[int, str, str]]] = {}
        for line in ps_out.splitlines():
            m = re.match(r"^\s*(\d+)\s+(\d+)\s+(\S+)\s+(.*)$", line)
            if not m:
                continue
            pid, ppid, comm, args = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4).strip()
            children_by_ppid.setdefault(ppid, []).append((pid, comm, args))

        # Walk down from terminal_pid to find active leaf command (e.g. login -> zsh -> ssh/pytest)
        frontier = list(children_by_ppid.get(terminal_pid, []))
        descendants: list[tuple[int, str, str]] = []
        visited: set[int] = set()
        while frontier:
            pid, comm, args = frontier.pop(0)
            if pid in visited:
                continue
            visited.add(pid)
            descendants.append((pid, comm, args))
            frontier.extend(children_by_ppid.get(pid, []))

        if not descendants:
            return {}

        # Prefer the deepest non-shell command if one is running; else latest shell
        shells = {"login", "-zsh", "zsh", "bash", "-bash", "fish", "sh"}
        non_shells = [d for d in descendants if d[1].split("/")[-1] not in shells]
        chosen = non_shells[-1] if non_shells else descendants[-1]
        out: dict[str, object] = {
            "child_pid": chosen[0],
            "command": chosen[2][:160],
        }
        cwd_out = run_cmd(["lsof", "-a", "-p", str(chosen[0]), "-d", "cwd", "-Fn"], timeout_s=0.35)
        if cwd_out:
            for ln in cwd_out.splitlines():
                if ln.startswith("n/"):
                    out["cwd"] = ln[1:]
                    break
        return out
