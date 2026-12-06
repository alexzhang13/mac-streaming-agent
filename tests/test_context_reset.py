"""Reset control and persistence checks without loading a model."""
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock
import uuid

import pytest

from core.agent.loop import TinyJarvisAgent, _Stop


def agent_for_reset(tmp_path, *, loaded):
    agent = TinyJarvisAgent.__new__(TinyJarvisAgent)
    agent._live_evidence = {}
    agent.state_dir = tmp_path
    agent._stream = Mock() if loaded else None
    agent.chatty = False
    agent.with_llm = loaded
    agent._model_loaded = loaded
    agent._context_reset_pending = None
    agent._context_reset_id = None
    agent._context_reset_error = None
    agent._inbox = deque(["old observation"])
    agent._on_screen = deque([(1, "old screen")])
    agent._unseen = 3
    agent._recent_screenshots = deque([("old.jpg", "old screen")])
    agent._fed_screenshots = {"old.jpg"}
    agent.tools = SimpleNamespace(found=[{"text": "old result"}])
    agent._shrunk = True
    agent._last_think = 10
    agent._stall_told = False
    agent._context_needs_observation = False
    agent._last_tok_s = agent._last_tok_ms = 30
    agent.trace = Mock()
    return agent


@pytest.mark.parametrize("loaded", [False, True])
def test_hud_request_clears_context_and_persisted_cache_but_keeps_memory(tmp_path, loaded):
    agent = agent_for_reset(tmp_path, loaded=loaded)
    memory = tmp_path / "memory"
    memory.mkdir()
    note = memory / "now.md"
    note.write_text("Keep this durable note")
    history = tmp_path / "history.db"
    history.write_bytes(b"keep history")
    index = tmp_path / "memory.index.db"
    index.write_bytes(b"keep index")
    agent.kv_path.write_bytes(b"old saved context")
    request_id = str(uuid.uuid4())
    control = tmp_path / "control"
    control.mkdir()
    request = control / "reset-context.request"
    request.write_text(request_id)

    agent._poll_context_reset()
    assert agent._context_reset_pending == request_id
    assert not request.exists()
    # Polling does not mutate stream state while a turn may be in progress.
    if loaded:
        agent._stream.reset.assert_not_called()
    agent.work()  # Reset takes precedence even if no model is loaded.

    if loaded:
        agent._stream.reset.assert_called_once_with()
    assert agent._context_reset_id == request_id
    assert agent._context_reset_pending is None
    assert agent._context_reset_error is None
    assert not agent.kv_path.exists()
    assert not agent._inbox and agent._unseen == 0
    assert not agent._on_screen
    assert not agent._recent_screenshots and not agent._fed_screenshots
    assert not agent.tools.found
    assert agent._context_needs_observation is True
    assert note.read_text() == "Keep this durable note"
    assert history.read_bytes() == b"keep history"
    assert index.read_bytes() == b"keep index"


def test_reset_stops_background_work_but_waits_for_current_user_answer(tmp_path):
    agent = agent_for_reset(tmp_path, loaded=True)
    agent._context_reset_pending = str(uuid.uuid4())
    agent._boost = False
    with pytest.raises(_Stop, match="context reset"):
        agent._check_stop()
    agent._boost = True
    agent._must_unload = False
    agent._questions = deque()
    agent._check_stop()
    agent._stream.reset.assert_not_called()


def test_reset_failure_is_reported_instead_of_acknowledged_as_success(tmp_path):
    agent = agent_for_reset(tmp_path, loaded=True)
    request_id = str(uuid.uuid4())
    agent._context_reset_pending = request_id
    agent._stream.reset.side_effect = RuntimeError("reset failed")
    agent.work()
    assert agent._context_reset_id == request_id
    assert agent._context_reset_error == "reset failed"


def test_first_capture_after_reset_seeds_full_text_even_if_deduped(tmp_path):
    from core.control import Strategy
    from core.env import Observation

    agent = agent_for_reset(tmp_path, loaded=True)
    obs = Observation(
        ts=100, app_name="Editor", bundle_id="test.editor", window_id=1,
        window_title="Current document", scraper="test", extraction_method="test", context_key="editor",
        text="Current document full contents", delta_text="only a delta", is_deduped=True,
    )
    agent.env = SimpleNamespace(
        enable_screen=True, last_observe_error=None, observe_failures=0,
        screen=SimpleNamespace(budget=SimpleNamespace(poll_interval_s=10)),
        step=Mock(return_value=SimpleNamespace(observation=obs)),
    )
    agent._context_needs_observation = True
    agent._last_screen_t = agent._last_tick = 0
    agent._ran = False
    agent._last_sensing_error = None
    agent._strategy = Strategy.FULL_BURST
    agent.enforce_policy = False
    agent.window_id = None
    agent.clock = lambda: 100
    agent._on_screen = deque()
    agent._questions = deque()
    agent.hud_state_path = tmp_path / "hud.json"
    agent.build_hud_payload = Mock(return_value={})
    agent._inbox.clear()

    agent.tick()

    assert agent.env.step.call_args.kwargs["observe_screen"] is True
    assert agent.env.step.call_args.kwargs["force_ocr"] is True
    assert len(agent._inbox) == 1
    assert "Current document full contents" in agent._inbox[0]
    assert "only a delta" not in agent._inbox[0]
    assert agent._context_needs_observation is False
