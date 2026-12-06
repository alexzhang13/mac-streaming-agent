"""A stalled or broken screen observer must never stop the agent loop.

Two regressions, in the order they happened on 2026-12-02:

1. `MacObserverClient._call` did an unbounded `readline()` on the Swift daemon from the
   agent's single main thread. When the daemon stalled in ScreenCaptureKit / Vision / AX,
   the whole loop froze at 0% CPU -- no ticks, no notifications, no HUD updates, nothing
   in the log.
2. Bounding that read fixed the freeze but turned it into a crash: the `MacObserverError`
   unwound through `observe()` -> `env.step()` -> `tick()` -> `run()` and ended the process
   with `MacObserver daemon did not answer 'ocr_window' within 8s`.

Losing the screen text for one tick is the correct cost. The loop keeps running.
"""

from __future__ import annotations

import queue
import threading
import time

import pytest

from core.env.observer import MacObserverClient, MacObserverError


class _HangingProc:
    """A daemon that accepts a request and never answers."""

    def __init__(self):
        self.stdin = self
        self.stdout = self  # present but never produces a line
        self.stderr = self
        self.written: list[str] = []
        self.killed = False

    def write(self, s):
        self.written.append(s)

    def flush(self):
        pass

    def poll(self):
        return None

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        return 0


def _client_with_hanging_daemon(timeout_s: float = 0.2) -> MacObserverClient:
    client = MacObserverClient()
    client.REPLY_TIMEOUT_S = timeout_s
    client.OCR_TIMEOUT_S = timeout_s
    client._proc = _HangingProc()
    client._replies = queue.Queue()  # nothing will ever arrive
    return client


def test_a_silent_daemon_raises_instead_of_blocking_forever():
    client = _client_with_hanging_daemon(0.2)
    started = time.monotonic()
    with pytest.raises(MacObserverError, match="did not answer"):
        client.ocr_window(1, level="fast")
    elapsed = time.monotonic() - started
    assert elapsed < 5.0, f"the call blocked for {elapsed:.1f}s; it must give up on its deadline"
    assert client.timeouts == 1
    assert client._proc is None, "an unresponsive daemon must be recycled, not reused"


def test_ocr_gets_a_longer_deadline_than_cheap_calls():
    # Capture + Vision OCR is in a different class from a window-list query. One shared 8 s
    # bound made OCR time out on a loaded Mac during ordinary use.
    assert MacObserverClient.OCR_TIMEOUT_S > MacObserverClient.REPLY_TIMEOUT_S


def test_a_recycled_daemon_leaves_no_stale_replies():
    client = _client_with_hanging_daemon(0.1)
    client._replies.put('{"stale": true}\n')
    client._replies.put('{"also_stale": true}\n')
    client._stop_locked()
    assert client._replies.empty(), "replies from a dead daemon would desync the next one"


def test_the_agent_environment_survives_any_observer_failure():
    """The outer net in AgentEnvironment.step: sensing is the least important thing it does."""
    from core.agent.environment import AgentEnvironment

    class _ExplodingScreen:
        budget = type("B", (), {"poll_interval_s": 1.0})()
        observer = None

        def observe(self, **_):
            raise MacObserverError("daemon did not answer 'ocr_window' within 8s; recycled it")

        def set_budget(self, _budget):
            pass

        def close(self):
            pass

    env = AgentEnvironment(screen=_ExplodingScreen(), enable_screen=True, persist_history=False)
    try:
        snap = env.step(observe_screen=True)  # must not raise
    finally:
        env.sensors.close()

    assert snap.observation is None
    assert env.observe_failures == 1
    assert "did not answer" in (env.last_observe_error or "")
    # And the rest of the tick still did its job.
    assert snap.metrics is not None and snap.decision is not None


def test_a_capture_failure_degrades_the_observation_rather_than_dropping_it():
    """An OCR timeout costs the screen text, not the window title and AX scrape."""
    from core.env.environment import MacEnvironment

    calls: list[int] = []

    class _Obs:
        def ocr_window(self, window_id, **_):
            calls.append(window_id)
            raise MacObserverError("timed out")

    env = MacEnvironment.__new__(MacEnvironment)
    env.observer = _Obs()
    env.capture_failures = 0
    env._consecutive_capture_failures = 0
    env._capture_blocked_until = 0.0
    env.last_capture_error = None

    assert env._try_ocr_window(42, level="fast") is None
    assert calls == [42]
    assert env.capture_failures == 1
    assert "timed out" in (env.last_capture_error or "")


def test_repeated_capture_failures_stop_the_agent_paying_the_deadline_every_poll():
    """Capture runs on the agent's only thread, so retrying a broken daemon starves the loop."""
    from core.env.environment import MacEnvironment

    calls: list[int] = []

    class _Obs:
        def ocr_window(self, window_id, **_):
            calls.append(window_id)
            raise MacObserverError("did not answer 'ocr_window' within 10s; recycled it")

    env = MacEnvironment.__new__(MacEnvironment)
    env.observer = _Obs()
    env.capture_failures = 0
    env._consecutive_capture_failures = 0
    env._capture_blocked_until = 0.0
    env.last_capture_error = None

    for _ in range(6):
        assert env._try_ocr_window(7, level="fast") is None
    assert len(calls) == MacEnvironment.CAPTURE_FAILURES_BEFORE_BACKOFF, (
        f"kept calling a broken daemon {len(calls)} times; the breaker should have opened"
    )
    assert "capture disabled" in (env.last_capture_error or "")


def test_a_refused_tcc_grant_also_opens_the_breaker():
    """A denied capture returns an error field rather than raising, and costs just as much."""
    from core.env.environment import MacEnvironment

    calls: list[int] = []

    class _Obs:
        def ocr_window(self, window_id, **_):
            calls.append(window_id)
            return {"error": "capture_failed: The user declined TCCs for window capture", "text": ""}

    env = MacEnvironment.__new__(MacEnvironment)
    env.observer = _Obs()
    env.capture_failures = 0
    env._consecutive_capture_failures = 0
    env._capture_blocked_until = 0.0
    env.last_capture_error = None

    for _ in range(5):
        assert env._try_ocr_window(9, level="fast") is None
    assert len(calls) == MacEnvironment.CAPTURE_FAILURES_BEFORE_BACKOFF
    assert "declined TCC" in (env.last_capture_error or "")


def test_a_good_capture_closes_the_breaker_again():
    from core.env.environment import MacEnvironment

    state = {"fail": True}

    class _Obs:
        def ocr_window(self, window_id, **_):
            if state["fail"]:
                raise MacObserverError("timed out")
            return {"text": "hello", "error": None}

    env = MacEnvironment.__new__(MacEnvironment)
    env.observer = _Obs()
    env.capture_failures = 0
    env._consecutive_capture_failures = 0
    env._capture_blocked_until = 0.0
    env.last_capture_error = None

    assert env._try_ocr_window(1) is None
    state["fail"] = False
    assert env._try_ocr_window(1) == {"text": "hello", "error": None}
    assert env._consecutive_capture_failures == 0, "one success must reset the failure streak"


def test_the_reader_thread_does_not_keep_the_process_alive():
    client = MacObserverClient()
    before = threading.active_count()
    client._replies.put("ignored\n")
    client._stop_locked()
    assert threading.active_count() <= before + 1


class _CancellableProc:
    def __init__(self, reply=None):
        self.stdin = self.stdout = self
        self.dead = threading.Event()
        self.written = threading.Event()
        self.reply = reply

    def write(self, text):
        if '"quit"' in text:
            self.dead.set()
        else:
            self.written.set()

    def flush(self):
        pass

    def __iter__(self):
        return self

    def __next__(self):
        if self.reply is not None:
            reply, self.reply = self.reply, None
            return reply
        assert self.dead.wait(3), "fake process was not stopped"
        raise StopIteration

    def poll(self):
        return 0 if self.dead.is_set() else None

    def kill(self):
        self.dead.set()

    def wait(self, timeout=None):
        assert self.dead.wait(timeout)
        return 0


def test_cancel_pending_unblocks_request_without_waiting_for_its_lock():
    client = MacObserverClient()
    proc = _CancellableProc()
    client._proc = proc
    client._start_reader(proc)
    errors = []
    finished = threading.Event()
    def request():
        try:
            client._call({"cmd": "snapshot"})
        except MacObserverError as error:
            errors.append(str(error))
        finally:
            finished.set()
    thread = threading.Thread(target=request)
    thread.start()
    try:
        assert proc.written.wait(1)
        client.cancel_pending()
        assert finished.wait(1)
        assert errors and proc.dead.is_set()
        with pytest.raises(MacObserverError, match="cancelled"):
            client._call({"cmd": "snapshot"})
    finally:
        proc.kill()
        thread.join(1)
        client.close()
    assert not thread.is_alive()


def test_retiring_reader_cannot_put_eof_into_replacement_daemon_queue():
    client = MacObserverClient()
    old = _CancellableProc()
    client._start_reader(old)
    old_reader = client._reader
    new = _CancellableProc('{"generation": "new"}\n')
    client._proc = new
    client._start_reader(new)
    new_reader = client._reader
    try:
        assert client._replies.get(timeout=1) == '{"generation": "new"}\n'
        old.kill()
        old_reader.join(1)
        assert client._replies.empty(), "old reader poisoned the new daemon's reply stream"
    finally:
        old.kill()
        new.kill()
        old_reader.join(1)
        new_reader.join(1)
        client.close()


def test_cancellation_during_process_start_does_not_leave_a_new_daemon(monkeypatch):
    client = MacObserverClient()
    proc = _CancellableProc()
    monkeypatch.setattr(client, "ensure_binary", lambda: "/fake/observer")
    def spawn(*_, **__):
        client.cancel_pending()  # request lock is held, but process not assigned yet
        return proc
    monkeypatch.setattr("core.env.observer.subprocess.Popen", spawn)
    with pytest.raises(MacObserverError, match="cancelled"):
        client._call({"cmd": "snapshot"})
    assert proc.dead.is_set()
    assert client._proc is None


def test_the_daemon_exits_when_its_agent_dies_even_mid_request():
    """A stalled daemon used to outlive the agent and keep burning CPU.

    The daemon normally notices its agent through EOF on stdin, but capture and Vision OCR run on
    the same loop, so a request that stalls -- which a refused screen-recording grant causes --
    never returns to `readLine`. Two such daemons were found reparented to launchd at ~17% CPU
    each. The parent is now watched on its own thread. SIGKILL here on purpose: no cleanup code
    of ours gets to run, so this tests the daemon's own behaviour and nothing else.
    """
    import subprocess
    import sys
    import time

    from core.env.observer import DEFAULT_BINARY

    if not DEFAULT_BINARY.exists():
        pytest.skip("MacObserver release binary is not built")

    owner = subprocess.Popen(
        [sys.executable, "-c",
         f"import subprocess, time;"
         f"p = subprocess.Popen([{str(DEFAULT_BINARY)!r}, '--daemon'],"
         f" stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True);"
         f"print(p.pid, flush=True); time.sleep(120)"],
        stdout=subprocess.PIPE, text=True,
    )
    try:
        daemon_pid = int(owner.stdout.readline().strip())
        alive = lambda pid: subprocess.run(["ps", "-p", str(pid)], capture_output=True).returncode == 0
        assert alive(daemon_pid)

        owner.kill()
        owner.wait()
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and alive(daemon_pid):
            time.sleep(0.5)
        orphaned = alive(daemon_pid)
        if orphaned:
            subprocess.run(["kill", "-9", str(daemon_pid)])
        assert not orphaned, "the daemon outlived its parent and had to be killed"
    finally:
        if owner.poll() is None:
            owner.kill()


def test_the_capture_breaker_recovers_fast_from_a_hiccup_and_still_gives_up_on_a_broken_grant():
    """A flat 120 s breaker turned one transient failure into two minutes of silence.

    Measured 2026-12-02: a 180 s --full-blast run produced 2 observations and 1 notification
    after a single `capture_failed` (two agents were capturing at once). The backoff now starts
    at CAPTURE_BACKOFF_S and doubles, so a hiccup costs seconds while a genuinely refused grant
    still reaches the ceiling and stops costing the loop its deadline every poll.
    """
    from core.env.environment import MacEnvironment

    env = MacEnvironment.__new__(MacEnvironment)
    env.capture_failures = 0
    env._capture_blocked_until = 0.0
    env.last_capture_error = None

    # Just past the threshold: the first backoff is short, not the ceiling.
    env._consecutive_capture_failures = MacEnvironment.CAPTURE_FAILURES_BEFORE_BACKOFF
    assert env._capture_backoff_s() == MacEnvironment.CAPTURE_BACKOFF_S
    assert MacEnvironment.CAPTURE_BACKOFF_S <= 10.0, "a hiccup must not silence the agent for long"

    # It doubles while failures keep coming...
    env._consecutive_capture_failures += 1
    assert env._capture_backoff_s() == MacEnvironment.CAPTURE_BACKOFF_S * 2
    env._consecutive_capture_failures += 1
    assert env._capture_backoff_s() == MacEnvironment.CAPTURE_BACKOFF_S * 4

    # ...and is capped, so a refused grant is not retried forever at ever longer intervals.
    env._consecutive_capture_failures += 50
    assert env._capture_backoff_s() == MacEnvironment.CAPTURE_BACKOFF_MAX_S

    # A good capture closes it, so the next hiccup starts short again.
    class _Ok:
        def ocr_window(self, window_id, **_):
            return {"text": "back", "char_count": 4}

    env.observer = _Ok()
    assert env._try_ocr_window(7, level="fast") is not None
    assert env._consecutive_capture_failures == 0
    env._consecutive_capture_failures = MacEnvironment.CAPTURE_FAILURES_BEFORE_BACKOFF
    assert env._capture_backoff_s() == MacEnvironment.CAPTURE_BACKOFF_S
