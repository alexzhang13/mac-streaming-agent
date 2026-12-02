"""Jarvis computer-use research agent over the simulated desktop.

The agent works in cycles of four phases, so it alternates between its tools:

  plan    → read Notion (brief, log, backlog) and pick the next idea
  search  → look it up in the browser (offline simulated web + project wiki)
  execute → try the idea as a small Python experiment in the sandboxed terminal
  note    → write the experiment up in Notion (and maybe notify the user)

Each step is one stateless LLM call: a fixed system prompt plus a short state message (screen,
experiment index, the current cycle's scratch). Long-term memory is Notion itself, so the prompt
stays a few KB however long the agent runs. Inference goes to Prime Inference (OpenAI-compatible);
the environment is simulated, so no user activity data is sent.

Usage:
  uv run python -m experiments.cu_demo.agent --cycles 6 --out experiments/cu_demo/runs/run1
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from core.monitor.memory import process_bytes
from core.monitor.sensors import _sysctl_u32

from .desktop import Desktop

PHASES = {
    "plan": {
        "tools": ["notion_open", "notion_list", "notion_check"],
        "budget": 3,
        "goal": "Read your notes (the Experiment log index is above; open \"Ideas backlog\" or \"Project brief\" if needed) "
        "and choose ONE idea not yet in the log. Do not pick the same topic as the previous two experiments "
        "(see the log index); prefer open backlog items on other questions from the Project brief. "
        "Finish with next_phase and args {\"idea\": \"<one sentence>\", \"hypothesis\": \"<what you expect and why>\"}.",
    },
    "search": {
        "tools": ["search", "open_url"],
        "budget": 4,
        "goal": "Look up what you need to design a realistic experiment: search, then open_url at least one relevant "
        "result and pull concrete parameters (sizes, thresholds, formulas). Finish with next_phase and args "
        "{\"findings\": \"<key facts, each with its URL>\"}.",
    },
    "execute": {
        "tools": ["run_python"],
        "budget": 4,
        "goal": "Test the idea with small, fast Python (numpy ok; <5 s; print a compact table of numbers). Run a baseline "
        "AND a sweep or robustness variant (e.g. vary a parameter, add noise, a second seed) so the result shows a "
        "trade-off, not a single number. Fix and rerun on errors. Finish with next_phase and args "
        "{\"result\": \"<the printed numbers and what they mean>\"}.",
    },
    "note": {
        "tools": ["notion_append", "notion_create", "notion_check", "notify", "run_python"],
        "budget": 4,
        "goal": "Write it up (you may run_python up to 2 times first to compute summary numbers; those outputs count as results): notion_append to page \"Experiment log\" ONE entry headed '## {eid} · <short title>' with bullets "
        "Question / Method / Result (the real printed numbers) / Takeaway (a concrete recommendation for the agent's "
        "design, with a number) / Caveat / Sources (URLs) / Next. Then notion_append 1-2 NEW follow-up ideas to "
        "\"Ideas backlog\" as '- [ ] ...' and notion_check the idea you just did (if it was on the backlog). If the "
        "takeaway is useful to the researcher, notify them in one sentence. Then next_phase.",
    },
}
ORDER = ["plan", "search", "execute", "note"]

SYSTEM = """You are Jarvis, a research assistant agent operating a simulated Mac desktop with three apps:
Notion (your notebook), a Browser (search + open pages), and a Terminal (sandboxed Python).
You help a project that builds an always-on, private, low-overhead local LLM agent for Apple Silicon Macs.
You work in cycles: plan → search → execute → note. Your Notion notes are your long-term memory and the
deliverable, so make them concrete, numeric, and useful to the researcher.

Actions (use exactly these names and args):
- notion_list {}                                  list pages
- notion_open {"page": str}                       open/read a page
- notion_create {"title": str, "text": str}       new page (markdown)
- notion_append {"page": str, "text": str}        append markdown to a page
- notion_check {"page": "Ideas backlog", "item": str}   tick a backlog checkbox
- search {"query": str}                           search the web + project wiki
- open_url {"url": str}                           open a result URL
- run_python {}  + a ```python block after the JSON   run Python (numpy + stdlib only; 128 MB, 20 s cap), returns
                                                  stdout. Put the code in the fenced block, NOT inside the JSON.
- notify {"text": str}                            short notification to the user (max 1 per cycle)
- next_phase {...}                                finish the current phase (see phase goal)

{datasets}
Reply with ONE JSON object (plus, for run_python only, one ```python block after it):
{"thought": "<one short sentence>", "action": "<name>", "args": {...}}

Rules:
- One action per reply, and only the actions allowed in the current phase.
- Good experiments are falsifiable and non-trivial: avoid comparisons that are decided by construction (e.g. an
  oracle that sees the answer), use parameters from your sources or the real data file, and measure a trade-off
  (benefit AND cost, e.g. accuracy vs memory, responsiveness vs flapping).
- Keep experiments light: event-level arrays, not per-second grids over hours; no pandas/scipy.
- Avoid circular setups (e.g. predicting a label from a feature derived from that same label).
- Never invent numbers: report exactly what the code printed. Write the whole log entry in ONE notion_append,
  under 15 lines.
- Do not repeat an experiment already in the log; build on earlier results."""



# ----------------------------------------------------------------------------------------------
# Prime Inference client (stdlib only)
# ----------------------------------------------------------------------------------------------
def _prime_config() -> tuple[str, str, str]:
    """API key, inference URL and team id (team billing, as the `prime` CLI does) from env or ~/.prime."""
    key = os.environ.get("PRIME_API_KEY", "")
    url = os.environ.get("PRIME_INFERENCE_URL", "")
    team = os.environ.get("PRIME_TEAM_ID", "")
    cfg_path = Path.home() / ".prime" / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        key = key or cfg.get("api_key", "")
        url = url or cfg.get("inference_url", "")
        team = team or cfg.get("team_id") or ""
    if not key:
        raise SystemExit("No Prime API key: run `prime login` or set PRIME_API_KEY.")
    return key, (url or "https://api.pinference.ai/api/v1").rstrip("/"), team


class PrimeLLM:
    def __init__(self, model: str, max_tokens: int = 2400, temperature: float = 0.3):
        self.key, self.base, self.team = _prime_config()
        self.model, self.max_tokens, self.temperature = model, max_tokens, temperature

    def chat(self, messages: list[dict]) -> dict:
        body = json.dumps(
            {"model": self.model, "messages": messages, "max_tokens": self.max_tokens, "temperature": self.temperature}
        ).encode()
        req = urllib.request.Request(
            f"{self.base}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self.key}",
                "Content-Type": "application/json",
                "Accept-Encoding": "gzip",
                **({"X-Prime-Team-ID": self.team} if self.team else {}),
            },
        )
        t0 = time.perf_counter()
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    raw = r.read()
                    gz = r.headers.get("Content-Encoding") == "gzip"
                break
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == 3 or (isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code != 429):
                    raise
                time.sleep(2 * (attempt + 1))
        data = json.loads(gzip.decompress(raw) if gz else raw)
        msg = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        return {
            "content": msg.get("content") or "",
            "latency_s": time.perf_counter() - t0,
            "bytes_up": len(body),
            "bytes_down": len(raw),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0,
            "cost": usage.get("cost", 0) or 0,
        }


def parse_action(text: str) -> dict | None:
    """First JSON object with an "action" key. Tolerates raw newlines in strings (strict=False), code fences,
    and code given in a ```python block after the JSON instead of inside it."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    dec = json.JSONDecoder(strict=False)
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except ValueError:
            continue
        if isinstance(obj, dict) and "action" in obj:
            if not isinstance(obj.get("args"), dict):
                obj["args"] = {}
            if obj["action"] == "run_python" and not obj["args"].get("code"):
                fence = re.search(r"```[A-Za-z0-9]*[ \t]*\n(.*?)```", text, flags=re.S)
                if fence:
                    obj["args"]["code"] = fence.group(1)
            return obj
    # Salvage: the JSON is broken (usually escaped code), but the action name and a code block are readable.
    name = re.search(r'"action"\s*:\s*"(\w+)"', text)
    fence = re.search(r"```[A-Za-z0-9]*[ \t]*\n(.*?)```", text, flags=re.S)
    if name and name.group(1) == "run_python" and fence:
        return {"thought": "(salvaged)", "action": "run_python", "args": {"code": fence.group(1)}}
    return None


_NUM = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:,\d{3})*(?:\.\d+)?")


def _numbers(text: str) -> list[float]:
    out = []
    for tok in _NUM.findall(text):
        try:
            out.append(float(tok.replace(",", "")))
        except ValueError:
            pass
    return out


def unsupported_numbers(entry: str, outputs: list[str]) -> list[str]:
    """Numbers in the entry's Result bullet(s) that no experiment output supports.

    A number is supported if it matches a printed number (to rounding), or is a ratio, difference or
    percentage change of two printed numbers. Small integers (<= 10) are ignored (counts, labels, seeds).
    """
    result_lines = []
    capture = False
    for line in entry.splitlines():
        low = line.lower()
        if re.match(r"\s*[-*]\s*\**result", low):
            capture = True
        elif re.match(r"\s*[-*]\s*\**(takeaway|caveat|sources?|next|question|method)", low):
            capture = False
        if capture:
            result_lines.append(line)
    claimed = []
    for tok in _NUM.findall("\n".join(result_lines)):
        x = float(tok.replace(",", ""))
        if abs(x) > 10 or "." in tok:
            decimals = len(tok.split(".")[1]) if "." in tok else 0
            claimed.append((x, 0.5 * 10 ** -decimals))
    printed = sorted(set(_numbers("\n".join(outputs))))[:400]
    # fractions written as percents and back; values written in k / M / B units
    derived = {v for a in printed for v in (a * 100, a / 100, a / 1e3, a / 1e6, a / 1e9)}
    for i, a in enumerate(printed):
        for b in printed[max(0, i - 200): i + 200]:
            if b:
                derived.update((a / b, 100 * a / b, 100 * (a - b) / b, 100 * (b - a) / b, (a - b), a / b * 100 - 100))
    pool = printed + list(derived)

    def ok(x: float, half_unit: float) -> bool:
        tol = max(half_unit * 1.01, 0.002 * abs(x))
        return any(abs(abs(x) - abs(y)) <= tol for y in pool)

    return [f"{x:g}" for x, h in claimed if not ok(x, h)]


# ----------------------------------------------------------------------------------------------
# Agent
# ----------------------------------------------------------------------------------------------
class Jarvis:
    def __init__(self, desktop: Desktop, llm: PrimeLLM, out: Path, *, base_interval_s: float = 1.0):
        self.d, self.llm, self.out = desktop, llm, out
        self.base_interval_s = base_interval_s
        self.trace = (out / "trace.jsonl").open("w")
        self.totals = {"steps": 0, "bytes_up": 0, "bytes_down": 0, "prompt_tokens": 0, "completion_tokens": 0,
                       "cost": 0.0, "llm_s": 0.0, "parse_fails": 0, "peak_footprint_mb": 0.0}
        self.notifications: list[dict] = []
        self.reviews: list[dict] = []
        self.next_eid = self._next_eid()
        ds = desktop.terminal.datasets
        self.system = SYSTEM.replace("{datasets}", f"Data available to run_python (cwd is the sandbox):\n{ds}" if ds else "")

    def _next_eid(self) -> str:
        ids = [int(x) for x in re.findall(r"^## E(\d+)", self.d.notion.pages["Experiment log"].body, flags=re.M)]
        return f"E{max(ids, default=-1) + 1}"

    def _index(self) -> str:
        log = self.d.notion.pages["Experiment log"].body
        heads = re.findall(r"^## (.+)$", log, flags=re.M)
        todo = re.findall(r"^- \[ \] (.+)$", self.d.notion.pages["Ideas backlog"].body, flags=re.M)
        return ("Logged experiments: " + "; ".join(heads) + "\nOpen backlog: " + " | ".join(todo[:8]))

    def _footprint_mb(self) -> float:
        mb = process_bytes() / 2**20
        proc = self.d.terminal.repl.proc
        if proc is not None and proc.poll() is None:
            try:
                mb += process_bytes(proc.pid) / 2**20
            except OSError:
                pass
        return mb

    def _pace(self) -> float:
        """Back off when the Mac is under memory pressure: the user's work comes first."""
        level = _sysctl_u32("kern.memorystatus_vm_pressure_level", 1)  # 1 normal, 2 warn, 4 critical
        wait = self.base_interval_s * {1: 1, 2: 4, 4: 15}.get(level, 1)
        time.sleep(wait)
        return level

    def _review(self, entry: str, runs: list[tuple[str, str]]) -> str | None:
        """One cheap reviewer call: does the entry say what the outputs show? Returns feedback or None."""
        prompt = (
            "You review a lab-notebook entry against the raw output of the experiments it reports.\n"
            "Flag only real problems: a claim contradicted by the output (wrong direction, wrong comparison, "
            "misread table), a number not in the output, or a circular/trivial setup (the outcome is fixed by "
            "construction, e.g. using the label as a feature, or keeping the top-k items by the very weights that are "
            "then used to score retention, so the 'oracle' wins by definition). "
            "Style, length and missing detail are NOT problems.\n"
            'Reply with JSON only: {"ok": true} or {"ok": false, "problems": ["<short, specific>", ...]}\n\n'
            f"EXPERIMENT RUNS (all of this cycle, oldest first):\n{self._runs_digest(runs)}\n\nENTRY:\n{entry[:2500]}"
        )
        resp = self.llm.chat([{"role": "user", "content": prompt}])
        self._account(resp)
        m = re.search(r"\{.*\}", resp["content"], flags=re.S)
        try:
            verdict = json.loads(m.group(0), strict=False) if m else {"ok": True}
        except ValueError:
            return None
        self.reviews.append({"entry_head": entry.strip().splitlines()[0][:80] if entry.strip() else "", **verdict})
        if verdict.get("ok", True):
            return None
        return "; ".join(str(p) for p in verdict.get("problems", []))[:700] or None

    @staticmethod
    def _runs_digest(runs: list[tuple[str, str]], budget: int = 9000) -> str:
        """All runs of the cycle; outputs kept whole where possible, code trimmed first."""
        out_share = budget // max(1, len(runs))
        parts = []
        for i, (code, out) in enumerate(runs, 1):
            o = out[: max(600, out_share // 2)]
            c = code[: max(400, out_share - len(o))]
            parts.append(f"--- run {i} code ---\n{c}\n--- run {i} output ---\n{o}")
        return "\n".join(parts)

    def _account(self, resp: dict) -> None:
        t = self.totals
        for k in ("bytes_up", "bytes_down", "prompt_tokens", "completion_tokens", "cost"):
            t[k] += resp[k]
        t["llm_s"] += resp["latency_s"]
        t["review_calls"] = t.get("review_calls", 0) + 1

    def _guard_log(self, name: str, args: dict, eid: str, done: dict) -> str | None:
        """Checks on writes to the Experiment log: one entry per cycle, right header, numbers from real output."""
        page = str(args.get("page") or args.get("title") or "")
        if name not in ("notion_append", "notion_create") or "experiment log" not in page.lower():
            return None
        text = str(args.get("text") or args.get("body") or "")
        if done["logged"] and (done["replaced"] or not re.match(rf"\s*## {eid}\b", text)):
            return (f"{eid} is already logged (one entry per cycle). Continue with the Ideas backlog, notion_check, "
                    "notify, or next_phase.")
        if not re.match(rf"\s*## {eid}\b", text):
            return f"The entry must start with the header '## {eid} · <short title>'."
        if not done["run_ok"]:
            if "inconclusive" not in text.lower():
                return ("No experiment ran successfully this cycle, so there are no results to report. Log the entry "
                        "with 'Result: inconclusive (the code failed)' and what to fix next time.")
            return None
        bad = unsupported_numbers(text, done["outputs"])
        if bad:
            return ("Rejected by fact-check: these Result numbers do not appear in (or follow from) anything your "
                    f"experiments printed this cycle: {', '.join(bad[:8])}. Use the exact printed values.")
        if not done["reviewed"]:
            done["reviewed"] = True  # one review round per cycle, so the agent cannot get stuck
            problems = self._review(text, done["runs"])
            if problems:
                done["fix_runs"] = 2
                return ("Reviewer found problems. You may now run_python up to 2 times to fix the experiment, or just "
                        f"correct the entry (or state the issue in Caveat); then append it again: {problems}")
        return None

    def run(self, cycles: int, max_steps: int = 200) -> None:
        step = 0
        for cycle in range(1, cycles + 1):
            eid = self.next_eid
            scratch: list[str] = []
            notified = False
            done = {"open_url": 0, "run_ok": 0, "logged": False, "outputs": [], "extended": False, "reviewed": False, "runs": [], "replaced": False, "fix_runs": 0, "note_runs": 0, "note_extended": False}
            for phase in ORDER:
                spec = PHASES[phase]
                budget = spec["budget"]
                k = 0
                while k < budget:
                    if step >= max_steps:
                        return
                    step += 1
                    pressure = self._pace()
                    goal = spec["goal"].replace("{eid}", eid)
                    state = (
                        f"{self.d.observe()}\n{self._index()}\n\n"
                        f"Cycle {cycle} (experiment id {eid}) · PHASE: {phase.upper()} · step {k+1}/{budget}"
                        f" (on the last step you MUST call next_phase)\nPhase goal: {goal}\n"
                        f"Allowed actions now: {', '.join(spec['tools'] + ['next_phase'])}\n\n"
                        "This cycle so far:\n" + ("\n".join(scratch[-10:]) or "(nothing yet)")
                    )
                    resp = self.llm.chat([{"role": "system", "content": self.system}, {"role": "user", "content": state}])
                    act = parse_action(resp["content"])
                    if act is None:
                        self.totals["parse_fails"] += 1
                        act = {"thought": "(unparseable reply)", "action": "noop", "args": {}, "raw": resp["content"][-2000:]}
                    name, args = act["action"], act["args"]
                    last = k == budget - 1
                    gate = None
                    if name == "next_phase" and not last:
                        if phase == "search" and not done["open_url"]:
                            gate = "Open at least one result with open_url before finishing the search phase."
                        elif phase == "execute" and not done["run_ok"]:
                            gate = "No successful run yet: run (or fix) the experiment before finishing."
                        elif phase == "note" and not done["logged"]:
                            gate = f"The entry '## {eid} · ...' is not in \"Experiment log\" yet: append it first."
                    if phase == "note" and not gate:
                        gate = self._guard_log(name, args, eid, done)
                    if act["action"] == "noop":
                        result = ("Your reply was not valid JSON. Reply with exactly one JSON object; for run_python you may "
                                  "put the code in a ```python block after the JSON.")
                    elif gate:
                        result = gate
                    elif name == "next_phase":
                        result = "phase complete"
                    elif name == "notify" and phase == "note" and not notified:
                        notified = True
                        text = str(args.get("text", ""))[:200]
                        self.notifications.append({"step": step, "cycle": cycle, "text": text})
                        result = "notification shown"
                    elif name == "run_python" and phase == "note" and (done["fix_runs"] > 0 or done["note_runs"] < 2):
                        if done["fix_runs"] > 0:
                            done["fix_runs"] -= 1
                        else:
                            done["note_runs"] += 1
                        budget += 1
                        result = self.d.act(name, args)
                        if "Traceback" not in result and not result.startswith(("stopped", "error")):
                            done["outputs"].append(result)
                            done["run_ok"] += 1
                        done["runs"].append((str(args.get("code", "")), result))
                    elif name == "run_python" and phase == "note":
                        result = "No more runs in the note phase: write the entry from the outputs you have."
                    elif name not in spec["tools"]:
                        hint = {"execute": " Notes are written in the NOTE phase, right after this one.",
                                "search": " Experiments run in the EXECUTE phase, right after this one.",
                                "plan": " Search comes in the next phase."}.get(phase, "")
                        result = f"{name} is not allowed in the {phase} phase (allowed: {', '.join(spec['tools'])}, next_phase).{hint}"
                    else:
                        if (phase == "note" and done["logged"] and name == "notion_append"
                                and "experiment log" in str(args.get("page", "")).lower()):
                            done["replaced"] = True  # a corrected version replaces the entry instead of duplicating it
                            result = self.d.notion.replace_section("Experiment log", eid, str(args.get("text", "")))
                        else:
                            result = self.d.act(name, args)
                        if name == "open_url" and not result.startswith("404"):
                            done["open_url"] += 1
                        if name == "run_python":
                            if "Traceback" not in result and not result.startswith("stopped"):
                                done["run_ok"] += 1
                                done["outputs"].append(result)
                            done["runs"].append((str(args.get("code", "")), result))
                        if name in ("notion_append", "notion_create") and re.search(
                            rf"^## {eid}\b", self.d.notion.pages["Experiment log"].body, flags=re.M
                        ):
                            done["logged"] = True
                    short = result if len(result) < 1400 else result[:1400] + " …"
                    arg_txt = json.dumps(args, ensure_ascii=False)
                    scratch.append(f"[{phase}] {name} {arg_txt[:900 if name == 'next_phase' else 300]}\n  → {short}")
                    self._record(step, cycle, eid, phase, act, result, resp, pressure, gate)
                    print(f"[{step:03d} c{cycle} {phase:7s}] {name:13s} {act.get('thought','')[:80]}"
                          f"{'  ⛔ ' + gate[:60] if gate else ''}"
                          f"  ({resp['latency_s']:.1f}s, {resp['bytes_up']/1024:.1f}↑/{resp['bytes_down']/1024:.1f}↓ KB, "
                          f"{self.totals['peak_footprint_mb']:.0f} MB)", flush=True)
                    k += 1
                    if name == "next_phase" and not gate:
                        break
                    if phase == "note" and k == budget and not done["logged"] and not done["note_extended"]:
                        done["note_extended"] = True
                        budget += 2  # one more chance to get an entry past the checks
                    if phase == "execute" and k == budget and not done["run_ok"] and not done["extended"]:
                        done["extended"] = True
                        budget += 2  # one retry window before giving up on the experiment
            self.d.terminal.reset()
            self.next_eid = self._next_eid()  # an unlogged cycle's id is reused, so the log has no gaps

    def _record(self, step, cycle, eid, phase, act, result, resp, pressure, gate=None):
        fp = self._footprint_mb()
        t = self.totals
        t["steps"] += 1
        for k in ("bytes_up", "bytes_down", "prompt_tokens", "completion_tokens", "cost"):
            t[k] += resp[k]
        t["llm_s"] += resp["latency_s"]
        t["peak_footprint_mb"] = max(t["peak_footprint_mb"], fp)
        rec = {
            "t": time.time(), "step": step, "cycle": cycle, "eid": eid, "phase": phase,
            "thought": act.get("thought", ""), "action": act["action"], "args": act["args"],
            "result": result[:3000], "blocked": bool(gate), "raw": act.get("raw", ""),
            "metrics": {"footprint_mb": round(fp, 1), "pressure_level": pressure,
                        **{k: resp[k] for k in ("latency_s", "bytes_up", "bytes_down", "prompt_tokens", "completion_tokens", "reasoning_tokens")},
                        "cum_bytes": t["bytes_up"] + t["bytes_down"], "cost": resp["cost"],
                        "cum_tokens": t["prompt_tokens"] + t["completion_tokens"], "cum_cost": round(t["cost"], 5)},
            "notifications": self.notifications[-1:] if self.notifications and self.notifications[-1]["step"] == step else [],
            "screen": self.d.snapshot(),
        }
        self.trace.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.trace.flush()

    def finish(self, started: float) -> dict:
        self.trace.close()
        notes = self.d.export_notes()
        (self.out / "notes").mkdir(exist_ok=True)
        for title, body in notes.items():
            (self.out / "notes" / f"{re.sub(r'[^A-Za-z0-9]+', '_', title).strip('_')}.md").write_text(body)
        summary = {**self.totals, "wall_s": time.time() - started, "model": self.llm.model,
                   "notifications": self.notifications, "reviews": self.reviews}
        (self.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen/qwen3.6-35b-a3b-fast")
    ap.add_argument("--cycles", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--interval", type=float, default=1.0, help="base seconds between steps")
    ap.add_argument("--out", type=Path, default=Path("experiments/cu_demo/runs/latest"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    desktop = Desktop(args.out)
    agent = Jarvis(desktop, PrimeLLM(args.model), args.out, base_interval_s=args.interval)
    started = time.time()
    try:
        agent.run(args.cycles, args.max_steps)
    finally:
        summary = agent.finish(started)
        desktop.close()
    print(json.dumps({k: v for k, v in summary.items() if k not in ("notifications", "reviews")}, indent=2))
    for r in summary["reviews"]:
        print(f"  🔎 {r.get('entry_head')}: ok={r.get('ok')} {r.get('problems', '')}")
    for n in summary["notifications"]:
        print(f"  🔔 c{n['cycle']}: {n['text']}")


if __name__ == "__main__":
    main()
