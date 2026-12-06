"""Bounded async sensing and lifecycle checks using fake screens, never a model/real capture."""
import sqlite3
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

from core.agent.capture import AsyncScreenCapture
from core.agent.environment import AgentEnvironment
from core.control import Strategy
from core.control.policy import NormalizedPressure, PolicyDecision
from core.env import CaptureBudget, Observation
from core.env.store import ObservationStore
from core.memory import MemoryFolder


def until(predicate, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    assert predicate(), "worker did not reach expected state"


def observation(text):
    return Observation(ts=time.time(), app_name="Test", bundle_id="test", window_id=1,
                       window_title="Test document", scraper="test", extraction_method="fake",
                       context_key="test", text=text, delta_text="incomplete delta")


class Screen:
    def __init__(self, *, block=False, fail=False, db=None, dedup_after_first=False):
        self.owner = threading.get_ident()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.cancelled = threading.Event()
        self.closed = threading.Event()
        self.block = block
        self.fail = fail
        self.dedup_after_first = dedup_after_first
        self.calls = []
        self.store = ObservationStore(db) if db else None

    def set_budget(self, budget):
        assert threading.get_ident() == self.owner
        self.budget = budget

    def observe(self, *, window_id=None, force_ocr=False):
        assert threading.get_ident() == self.owner
        self.calls.append((window_id, force_ocr, self.budget.profile))
        self.entered.set()
        if self.block and len(self.calls) == 1:
            assert self.release.wait(3), "test capture was not released/cancelled"
        if self.fail and len(self.calls) == 1:
            raise RuntimeError("temporary capture failure")
        obs = observation(f"frame {len(self.calls)} window {window_id}")
        if self.dedup_after_first and len(self.calls) > 1:
            obs = replace(obs, is_deduped=True, text="", delta_text="")
        if self.store:
            self.store.record(obs)
        return obs

    def cancel_pending(self):
        self.cancelled.set()
        self.release.set()

    def close(self):
        assert threading.get_ident() == self.owner
        if self.store:
            self.store.close()
        self.closed.set()


def setup_worker(**kwargs):
    holder = []
    def factory():
        screen = Screen(**kwargs)
        holder.append(screen)
        return screen
    budget = replace(CaptureBudget.preset("balanced"), poll_interval_s=0.05)
    worker = AsyncScreenCapture(factory, budget, capacity=2)
    return worker, holder


def test_poll_and_budget_changes_do_not_wait_for_blocked_capture_and_close_cancels():
    worker, holder = setup_worker(block=True)
    assert worker.poll() == ()
    until(lambda: holder and holder[0].entered.is_set())
    screen = holder[0]
    try:
        assert worker.status()["in_flight"]
        assert worker.poll() == ()  # would hang here if observe held the queue lock
        worker.set_budget(CaptureBudget.preset("minimal"))
        assert worker.budget.profile == "minimal"
        assert not screen.release.is_set()
    finally:
        worker.close()
    assert screen.cancelled.is_set() and screen.closed.is_set()
    assert not worker.status()["running"]
    assert worker.status()["shutdown_timed_out"] is False
    assert worker.poll() == ()  # close cannot accidentally restart the worker


def test_capture_keeps_running_without_consumer_and_queue_is_bounded(tmp_path):
    db = tmp_path / "history.db"
    worker, holder = setup_worker(db=db)
    worker.poll()
    try:
        until(lambda: worker.status()["dropped"] >= 3)
        result = worker.poll(request=False)
        assert len(result) == 2
        assert all(obs.delta_text == "" for obs in result)
        assert result[-1].text.startswith("frame ")
        assert worker.status()["queued"] == 0
        assert holder[0].owner != threading.get_ident()
    finally:
        worker.close()
    # Every captured frame was persisted by its SQLite owner, including queue overflow.
    with sqlite3.connect(db) as connection:
        assert connection.execute("select count(*) from observations").fetchone()[0] >= 5
    assert holder[0].closed.is_set()


def test_reset_rejects_old_inflight_result_and_repeated_force_requests_do_not_starve():
    worker, holder = setup_worker(block=True)
    worker.poll(window_id=10)
    until(lambda: holder and holder[0].entered.is_set())
    try:
        worker.invalidate()
        worker.set_budget(replace(CaptureBudget.preset("low_power"), poll_interval_s=0.05))
        worker.poll(window_id=20, force_ocr=True)
        generation = worker.status()["generation"]
        for _ in range(5):
            assert worker.poll(window_id=20, force_ocr=True) == ()
        assert worker.status()["generation"] == generation
        holder[0].release.set()
        until(lambda: worker.status()["queued"] > 0)
        result = worker.poll(request=False)
        assert all("window 20" in obs.text for obs in result)
        assert worker.status()["discarded"] >= 1
        assert holder[0].calls[1] == (20, True, "low_power")
        assert worker.status()["last_capture_ms"] is not None
    finally:
        worker.close()


def test_capture_exception_is_visible_and_worker_recovers():
    worker, _ = setup_worker(fail=True)
    worker.poll()
    try:
        until(lambda: worker.status()["observe_failures"] == 1)
        assert "temporary capture failure" in worker.status()["last_error"]
        until(lambda: worker.status()["queued"] > 0)
        assert worker.poll(request=False)
        assert worker.status()["last_error"] is None
        assert worker.status()["observe_failures"] == 1
    finally:
        worker.close()


def test_environment_drains_results_between_capture_ticks_and_logs_on_consumer(tmp_path):
    holder = []
    def factory():
        screen = Screen(block=True)
        holder.append(screen)
        return screen
    decision = PolicyDecision(Strategy.FULL_BURST, "test", NormalizedPressure())
    sensors = SimpleNamespace(profile=SimpleNamespace(), sample=lambda **_: None, close=lambda: None)
    policy = SimpleNamespace(evaluate=lambda *_, **__: decision)
    memory = MemoryFolder(tmp_path / "memory")
    with AgentEnvironment(sensors=sensors, policy=policy, memory=memory, capture_factory=factory) as env:
        assert env.step().observation is None
        until(lambda: holder and holder[0].entered.is_set())
        # Control/sensor step still returns while capture is blocked.
        assert env.step(observe_screen=False).observation is None
        holder[0].release.set()
        until(lambda: env.capture_status["queued"] > 0)
        snap = env.step(observe_screen=False)
        assert snap.observation is not None and snap.observations
        assert "frame 1" in snap.observation.text
        assert any("frame 1" in p.read_text() for p in memory.root.glob("log/**/*.md"))
    assert holder[0].closed.is_set()


def test_unchanged_ticks_cannot_evict_an_unread_meaningful_observation():
    worker, holder = setup_worker(dedup_after_first=True)
    worker.poll()
    try:
        until(lambda: holder and len(holder[0].calls) >= 6)
        result = worker.poll(request=False)
        assert len(result) == 2
        assert result[0].text.startswith("frame 1") and not result[0].is_deduped
        assert result[1].is_deduped
        assert worker.status()["dropped"] == 0
    finally:
        worker.close()
