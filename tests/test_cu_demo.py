"""Offline tests for the computer-use demo environment (no LLM calls)."""

from experiments.cu_demo.agent import parse_action, unsupported_numbers
from experiments.cu_demo.desktop import Desktop


def test_parse_action_variants():
    assert parse_action('{"thought":"t","action":"search","args":{"query":"q"}}')["args"] == {"query": "q"}
    # raw newline inside a JSON string (strict=False)
    assert parse_action('{"action":"run_python","args":{"code":"x=1\nprint(x)"}}')["args"]["code"] == "x=1\nprint(x)"
    # code in a fence after the JSON
    a = parse_action('{"action":"run_python","args":{}}\n```py\nprint(2)\n```')
    assert a["args"]["code"].strip() == "print(2)"
    # broken JSON, salvageable code block
    a = parse_action('{"action": "run_python", "args": {"code": "print(\\"x)}\n```python\nprint(3)\n```')
    assert a["action"] == "run_python" and "print(3)" in a["args"]["code"]
    assert parse_action("no json here") is None


def test_fact_check_accepts_printed_and_derived_numbers_only():
    out = ["Fixed: 33.49 | AIMD: 45.74\nflaps 1059 vs 246\nratio 0.0882"]
    entry = "## E9 · x\n- Result: 33.49 vs 45.74 (+36.6%), flaps 1,059 → 246 (-76.8%), 8.8%\n- Takeaway: 1234"
    assert unsupported_numbers(entry, out) == []
    assert unsupported_numbers("## E9\n- Result: RAM 1.2 GB, p=0.68, 512 tokens", out) == ["1.2", "0.68", "512"]


def test_backlog_dedupe_and_fuzzy_check(tmp_path):
    d = Desktop(tmp_path)
    try:
        r = d.act("notion_append", {"page": "Ideas backlog", "text": "- [ ] Hysteresis thresholds for pause/resume policy\n- [ ] A brand new idea about dHash gates"})
        assert "Skipped 1 duplicate" in r
        assert d.notion.pages["Ideas backlog"].body.count("dHash gates") == 1
        assert d.act("notion_check", {"page": "Ideas backlog", "item": "hysteresis threshold pause resume"}).startswith("Checked")
        assert "inconclusive" not in d.act("run_python", {"code": ""}) and "no code" in d.act("run_python", {"code": ""})
    finally:
        d.close()


def test_sandbox_has_numpy_and_no_network(tmp_path):
    d = Desktop(tmp_path)
    try:
        assert d.act("run_python", {"code": "import numpy as np; print(np.arange(4).sum())"}).strip() == "6"
        out = d.act("run_python", {"code": "import socket; socket.create_connection(('1.1.1.1', 443), timeout=2)"})
        assert "Error" in out or "error" in out
        assert "desktop_events.csv" in d.terminal.datasets or d.terminal.datasets == ""
    finally:
        d.close()
