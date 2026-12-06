"""Local demo contracts; no model, native capture or network required."""
import json
from pathlib import Path

import pytest

from experiments.opening_night.scenario import EXPECTED, SCENES, ReferenceAgent, grade


def advance_to(session, checkpoint):
    """Play until the scene carrying this checkpoint is current.

    Scene indices are not stable: the scenario is meant to grow and be re-paced, so tests find
    their checkpoints the same way the server does, by marker.
    """
    while SCENES[session.stage].get("checkpoint") != checkpoint:
        before = session.stage
        session.advance()
        assert session.stage != before, f"ran out of scenes before reaching {checkpoint}"
from experiments.opening_night.server import Session


def test_workspace_releases_only_current_source_and_never_the_answer_manifest(tmp_path):
    session = Session(tmp_path)
    data = session.workspace()
    assert set(data) == {"scene", "stage", "total", "draft"}
    assert "18:40" not in json.dumps(data)
    assert "Mara" not in json.dumps(data)
    assert "340" not in json.dumps(data)
    assert "expected" not in json.dumps(data)


def test_reference_demo_revises_facts_and_retrieves_after_context_reset(tmp_path):
    session = Session(tmp_path)
    advance_to(session, "reset")
    assert session.reference.context == []
    assert session.reference.reset_count == 1
    assert (session.reference.memory.root / "topics/opening-night.md").exists()
    advance_to(session, "ask")
    # Recall after the reset must give the FINAL value of each fact, not the first one seen:
    # the dock moved 18:30 -> 18:15, the keys went Leo -> Mara -> Theo, AV 250 -> 340 -> 410 -> 385.
    assert all(value in session.answer["text"] for value in ("18:15", "Theo", "385"))
    assert [call["tool"] for call in session.reference.calls][-2:] == ["search", "read"]
    advance_to(session, "fill")
    assert grade(session.draft)["correct"] == len(EXPECTED)
    notes = session.reference.notifications
    assert any("18:40" in n["body"] and "18:30" in n["body"] for n in notes)
    assert any("$340" in n["body"] and "$250" in n["body"] for n in notes)
    assert any("21:47" in n["body"] and "21:30" in n["body"] for n in notes), "curfew arithmetic"
    assert any("243" in n["body"] and "240" in n["body"] for n in notes), "overbooking"
    # A standing fact is not news every scene.
    assert len(notes) == len(set(n["body"] for n in notes)), [n["title"] for n in notes]
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["mode"] == "reference"
    assert report["runtime"] is None
    assert report["usage_samples"] == []


def test_reference_does_not_know_future_revisions_and_abstains_on_unknown_phone(tmp_path):
    reference = ReferenceAgent(tmp_path)
    reference.observe(SCENES[0])
    answer = reference.ask("Who has the keys and what is the cost?")
    assert "Leo" in answer and "$250" in answer
    assert "Mara" not in answer and "$340" not in answer
    assert "not supplied" in reference.ask("What is the courier's phone number?")


def test_live_mode_never_synthesizes_notifications_notes_or_metrics(tmp_path):
    session = Session(tmp_path)
    session.mode = "live"
    while session.stage < len(SCENES) - 1:
        session.advance()
    public = session.public()
    assert public["notifications"] == []
    assert public["files"] == []
    assert public["hud"] is None
    assert public["connection"] == "waiting"
    assert public["score"]["correct"] == 0
    with pytest.raises(ValueError):
        session.restart()


def test_live_reset_and_ask_use_isolated_real_agent_mailboxes(tmp_path):
    session = Session(tmp_path)
    session.mode = "live"
    session.reset()
    assert (session.agent_dir / "control/reset-context.request").read_text() == session.reset_id
    assert "waiting" in session.reset_status
    session.ask("Who has the keys?")
    qid, _ = session.pending_ask
    assert (session.agent_dir / "ask" / f"{qid}.question").read_text() == "Who has the keys?"
    (session.agent_dir / "ask" / f"{qid}.answer").write_text("Mara, from the saved chat.")
    (session.agent_dir / "hud_state.json").write_text(json.dumps(dict(
        mode="llm", context_reset_id=session.reset_id, context_reset_error=None,
        metrics={"agent_footprint_mb": 123}, runtime={"main_decode_tokens": 50},
        notification={"id":"actual-1", "title":"Real model", "body":"Actual model output"},
    )))
    session.tick()
    public = session.public()
    assert public["connection"] == "live"
    assert session.pending_ask is None and session.reset_id is None
    assert "Mara" in public["answer"]["text"]
    assert public["notifications"][0]["source"] == "model"
    assert public["samples"][0]["runtime"]["main_decode_tokens"] == 50


def test_grade_rejects_old_facts_and_restart_uses_fresh_memory(tmp_path):
    assert grade({"dock":"18:30", "keys":"Mara", "av":"340", "phone":"0123456",
                  "curfew":"22:30", "seats":"212"})["correct"] == 0
    assert grade(EXPECTED)["correct"] == len(EXPECTED)
    session = Session(tmp_path)
    for _ in range(7): session.advance()
    session.restart()
    assert session.stage == 0
    assert session.reference._facts()["keys"] == "Leo"
    assert session.draft["keys"] == ""


def test_stopped_model_startup_is_visible_and_exported_without_fake_metrics(tmp_path):
    session = Session(tmp_path)
    session.mode = 'live'
    guard = dict(reason='stopped: host memory guard', elapsed=3.3, peak_footprint_mib=2771,
                 guard_samples=[dict(elapsed=0, footprint_bytes=0), dict(elapsed=3, footprint_bytes=2000000000)])
    (tmp_path / 'guard-result.json').write_text(json.dumps(guard))
    data = session.public()
    assert data['connection'] == 'recorded'
    assert data['guard'] == guard
    assert data['hud'] is None and data['notifications'] == []
    session.export()
    html = (tmp_path / 'report.html').read_text()
    assert 'stopped: host memory guard' in html and '2771.0 MiB' in html
    assert 'No agent turns or recall result' in html


def test_unchanged_hud_does_not_create_duplicate_usage_samples(tmp_path):
    session = Session(tmp_path)
    session.mode = 'live'
    (session.agent_dir / 'hud_state.json').write_text(json.dumps({'mode':'llm'}))
    session.tick()
    session.tick()
    assert len(session.samples) == 1
