"""Loopback-only Opening Night testbed. No external assets, cloud services or model loading."""
from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import uuid

from .scenario import ReferenceAgent, SCENES, grade

ASSETS = Path(__file__).parent


class Session:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.agent_dir = self.root / "agent"
        self.agent_dir.mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.reference = ReferenceAgent(self.root / "reference")
        self.stage = 0
        self.mode = "reference"
        self.playing = False
        self.period = 3.0  # fast-paced by default: the scenario is meant to keep changing
        self.next_at = 0.0
        self.started_at = time.time()
        self.events = []
        self.samples = deque(maxlen=600)
        self.draft = {"dock": "", "keys": "", "av": "250", "phone": "", "curfew": "", "seats": "", "actions": ""}
        self.answer = None
        self.pending_ask = None
        self.reset_id = None
        self.reset_status = None
        self._last_note_id = None
        self._hud = None
        self._hud_mtime = None
        self._last_sample_mtime = None
        self.reference.observe(SCENES[0])
        self.event("scene", index=0, app=SCENES[0]["app"])

    def event(self, kind, **data):
        event = dict(kind=kind, ts=time.time(), **data)
        self.events.append(event)
        with (self.root / "events.jsonl").open("a") as file:
            file.write(json.dumps(event) + "\n")

    def workspace(self):
        # Deliberately excludes future scenes, answer keys, agent outputs and telemetry.
        return dict(scene=SCENES[self.stage], stage=self.stage, total=len(SCENES), draft=dict(self.draft))

    def memory_files(self):
        root = self.reference.memory.root if self.mode == "reference" else self.agent_dir / "memory"
        if not root.exists():
            return []
        files = [p for p in root.rglob("*.md") if p.is_file() and not p.is_symlink()]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return [dict(path=str(p.relative_to(root)), text=p.read_text(errors="replace")[:2000]) for p in files[:12]]

    def guard_result(self):
        try:
            return json.loads((self.root / "guard-result.json").read_text())
        except (OSError, ValueError):
            return None

    def public(self):
        hud = self._hud if self.mode == "live" else None
        live_age = time.time() - self._hud_mtime if self._hud_mtime else None
        guard = self.guard_result()
        recorded = guard is not None
        connection = "reference" if self.mode == "reference" else ("recorded" if recorded else ("live" if hud and live_age < 8 and hud.get("mode") == "llm" else "waiting"))
        notifications = self.reference.notifications[-8:] if self.mode == "reference" else [e for e in self.events if e["kind"] == "agent_notification"][-8:]
        return dict(**self.workspace(), mode=self.mode, playing=self.playing, connection=connection,
                    elapsed=time.time() - self.started_at, events=self.events[-50:], notifications=notifications,
                    calls=self.reference.calls[-8:] if self.mode == "reference" else self._live_tools(),
                    files=self.memory_files(), answer=self.answer, reset_status=self.reset_status,
                    reference_context=len(self.reference.context) if self.mode == "reference" else None,
                    hud=hud, samples=list(self.samples)[-180:], run_dir=str(self.root), guard=guard,
                    score=grade(self.draft) if self.stage == len(SCENES)-1 else None)

    def _live_tools(self):
        path = self.agent_dir / "trace.jsonl"
        if not path.exists():
            return []
        # Only expose tool names/arguments already emitted by the real agent, never an oracle.
        rows = []
        with path.open() as file:
            for line in deque(file, maxlen=300):
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("kind") == "tool":
                    rows.append(dict(tool=event.get("name"), args=event.get("args"), result=str(event.get("result", ""))[:500], source="model", ts=event.get("ts")))
        return rows[-10:]

    def restart(self):
        if self.mode != "reference":
            raise ValueError("Use a new run directory for an isolated real-agent evaluation.")
        self.reference = ReferenceAgent(self.root / "reference" / uuid.uuid4().hex[:8])
        self.stage = 0
        self.playing = False
        self.started_at = time.time()
        self.draft = {"dock": "", "keys": "", "av": "250", "phone": "", "curfew": "", "seats": "", "actions": ""}
        self.answer = self.reset_status = None
        self.reference.observe(SCENES[0])
        self.event("reference_restarted")

    def advance(self):
        if self.stage >= len(SCENES)-1:
            self.playing = False
            return
        self.stage += 1
        if self.mode == "reference":
            scene = SCENES[self.stage]
            self.reference.observe(scene)
            # Checkpoints are marked on the scene itself. They used to be hardcoded stage numbers,
            # which silently pointed at the wrong scenes as soon as the scenario grew.
            checkpoint = scene.get("checkpoint")
            if checkpoint == "reset":
                self.reset()
            if checkpoint == "ask":
                self.ask("Who has the venue keys, when does the loading dock close, and what is the final AV total?")
            if checkpoint == "fill":
                recalled = self.reference._facts()
                self.draft.update({k: recalled.get(k, "") for k in ("dock", "keys", "av", "curfew", "seats")})
                self.draft.update(phone="not supplied",
                                  actions="Programme overruns the curfew; room is overbooked. Courier slot already resolved at 17:50.")
                self.event("reference_presenter_filled_draft")
        self.event("scene", index=self.stage, app=SCENES[self.stage]["app"])
        if self.stage == len(SCENES)-1:
            self.playing = False
            self.export()

    def reset(self):
        if self.mode == "reference":
            self.reference.reset()
            self.reset_status = "Reference context cleared; saved memory kept."
        else:
            control = self.agent_dir / "control"
            control.mkdir(exist_ok=True)
            self.reset_id = str(uuid.uuid4())
            target = control / "reset-context.request"
            temporary = target.with_suffix(".tmp")
            temporary.write_text(self.reset_id)
            temporary.replace(target)
            self.reset_status = "Requested; waiting for real agent acknowledgement."
        self.event("context_reset_requested", source=self.mode)

    def ask(self, question):
        if not isinstance(question, str) or not question.strip() or len(question) > 2000:
            raise ValueError("Use a question of 1–2000 characters.")
        if self.mode == "reference":
            self.answer = dict(question=question, text=self.reference.ask(question), source="reference")
        else:
            if self.pending_ask:
                raise ValueError("Wait for the current answer before sending another question.")
            ask_dir = self.agent_dir / "ask"
            ask_dir.mkdir(exist_ok=True)
            qid = uuid.uuid4().hex[:8]
            temporary = ask_dir / f"{qid}.partial"
            temporary.write_text(question)
            temporary.rename(ask_dir / f"{qid}.question")
            self.pending_ask = (qid, question)
            self.answer = dict(question=question, text="Waiting for the real local agent…", source="model")
        self.event("question", source=self.mode, question=question)

    def export(self):
        report = dict(mode=self.mode, guard=self.guard_result(), completed=self.stage == len(SCENES)-1, score=grade(self.draft),
                      events=self.events, usage_samples=list(self.samples), answer=self.answer,
                      runtime=self._hud.get("runtime") if self._hud else None,
                      note="Reference is deterministic; live results are real agent outputs. Device power is not model-only power.")
        (self.root / "report.json").write_text(json.dumps(report, indent=2))
        from .report import write_report
        write_report(self.root / "report.html", self.public())

    def tick(self):
        with self.lock:
            if self.playing and time.monotonic() >= self.next_at:
                self.advance()
                self.next_at = time.monotonic() + self.period
            if self.mode != "live":
                return
            state = self.agent_dir / "hud_state.json"
            try:
                self._hud = json.loads(state.read_text())
                self._hud_mtime = state.stat().st_mtime
            except (OSError, ValueError):
                return
            hud = self._hud
            if self.reset_id and hud.get("context_reset_id") == self.reset_id:
                self.reset_status = hud.get("context_reset_error") or "Real agent acknowledged: working context reset."
                self.event("context_reset_ack", id=self.reset_id, error=hud.get("context_reset_error"))
                self.reset_id = None
            if self.pending_ask:
                qid, question = self.pending_ask
                path = self.agent_dir / "ask" / f"{qid}.answer"
                if path.exists():
                    self.answer = dict(question=question, text=path.read_text(), source="model")
                    self.event("answer", **self.answer)
                    self.pending_ask = None
            note = hud.get("notification")
            if note and note.get("id") != self._last_note_id:
                self._last_note_id = note.get("id")
                self.event("agent_notification", title=note.get("title"), body=note.get("body"), source="model")
            if self._last_sample_mtime == self._hud_mtime:
                return
            self._last_sample_mtime = self._hud_mtime
            sample = dict(ts=time.time(), metrics=hud.get("metrics"), context=hud.get("context"),
                          runtime=hud.get("runtime"), capture=hud.get("capture"))
            self.samples.append(sample)
            with (self.root / "usage.jsonl").open("a") as file:
                file.write(json.dumps(sample) + "\n")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    def __init__(self, address, session):
        self.session = session
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, payload, status=200):
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        with self.server.session.lock:
            if path == "/api/workspace":
                return self.reply(self.server.session.workspace())
            if path == "/api/state":
                return self.reply(self.server.session.public())
        assets = {"/": ("index.html", "text/html"), "/workspace": ("workspace.html", "text/html"),
                  "/profile-probe.js": (ASSETS.parent / "model_policy/profile-probe.js", "text/javascript"),
                  "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css")}
        if path not in assets:
            return self.reply({"error": "Not found"}, 404)
        name, content_type = assets[path]
        raw = (ASSETS / name).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-src 'self'")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        if self.headers.get("Origin") and self.headers["Origin"] != f"http://{self.headers.get('Host')}":
            return self.reply({"error": "Cross-origin writes are disabled"}, 403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size > 8192:
                raise ValueError("Request too large")
            data = json.loads(self.rfile.read(size) or b"{}")
            session = self.server.session
            with session.lock:
                if self.path == "/api/restart":
                    session.restart()
                elif self.path == "/api/profile-arm":
                    session.profile_arm = str(data.get("arm", ""))[:80]
                elif self.path == "/api/profile-probe":
                    allowed = {key:data.get(key) for key in ("wall_ts","visible","count","p50_ms","p95_ms","max_ms")}
                    allowed.update(received_at=time.time(),arm=getattr(session,"profile_arm",None),stage=session.stage)
                    with (session.root/"ui-probes.jsonl").open("a") as probe:
                        probe.write(json.dumps(allowed)+"\n")
                elif self.path == "/api/advance":
                    session.advance()
                elif self.path == "/api/play":
                    session.playing = bool(data.get("playing", True))
                    session.period = max(1, min(60, float(data.get("period", 3))))
                    session.next_at = time.monotonic() + session.period
                elif self.path == "/api/mode":
                    if data.get("mode") not in {"reference", "live"}:
                        raise ValueError("Unknown mode")
                    session.mode = data["mode"]
                    session.playing = False
                    session.event("mode", source=session.mode)
                elif self.path == "/api/draft":
                    for key in session.draft:
                        if key in data:
                            session.draft[key] = str(data[key])[:2000]
                    session.event("draft_edited", fields=list(data))
                elif self.path == "/api/reset-context":
                    session.reset()
                elif self.path == "/api/ask":
                    session.ask(data.get("question", ""))
                elif self.path == "/api/export":
                    session.export()
                elif self.path == "/api/grade":
                    if session.stage < len(SCENES)-1:
                        raise ValueError("Finish the released scenario before scoring")
                    return self.reply(grade(session.draft))
                else:
                    return self.reply({"error": "Not found"}, 404)
                return self.reply({"ok": True})
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self.reply({"error": str(error)}, 400)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--run-dir", type=Path, default=Path("experiments/opening_night/results") / time.strftime("%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    session = Session(args.run_dir)
    stop = threading.Event()
    def ticker():
        while not stop.wait(1):
            session.tick()
    thread = threading.Thread(target=ticker, daemon=True)
    thread.start()
    server = Server(("127.0.0.1", args.port), session)
    print(f"Opening Night: http://127.0.0.1:{server.server_port}\nWorkspace: http://127.0.0.1:{server.server_port}/workspace\nRun directory: {session.root}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.server_close()
        thread.join(2)
        session.export()

if __name__ == "__main__":
    main()
