"""Check prompt eviction boundaries without loading any model."""
from collections import deque
from unittest.mock import patch

import pytest

from core.agent.loop import TinyJarvisAgent
from core.agent.tools import Toolbox
from core.memory import FolderIndex, MemoryFolder


@pytest.mark.parametrize("steps", ["tick_new", "tick_stalled"])
def test_background_prompt_keeps_memory_on_disk_and_retrieves_only_on_demand(tmp_path, steps):
    folder = MemoryFolder(tmp_path / "memory")
    folder.write("now.md", "Obsolete task: debugging zebras.")
    folder.write("journal/2026-12-02.md", "Obsolete journal about zebras.")
    folder.write("topics/zebras.md", "Historical zebra reference.")
    agent = TinyJarvisAgent.__new__(TinyJarvisAgent)
    agent.clock = lambda: 1_800_000_000.0
    agent.memory = folder
    agent._on_screen = deque()
    news = "The last 2 [OBS] messages are new."

    # Prompt construction must not read stored notes. Supply empty notification metadata.
    with patch.object(agent, "_sent_today", return_value=[]), patch.object(
        folder, "read", side_effect=AssertionError("memory was read")
    ), patch("pathlib.Path.glob", side_effect=AssertionError("topics were listed")), patch(
        "pathlib.Path.read_text", autospec=True
    ) as read_text:
        # Load only prompt templates; fail if code tries to read the memory directory.
        # Use built-in open because Path.read_text is patched for this check.
        def template_only(path, *args, **kwargs):
            assert path.parent.name == "prompts", path
            with open(path) as file:
                return file.read()
        read_text.side_effect = template_only
        prompt = agent._tick_prompt(steps, news)

    assert news in prompt
    assert "newest [OBS]" in prompt
    assert "`read` and `search`" in prompt
    assert "Obsolete" not in prompt and "zebra" not in prompt
    assert "{" not in prompt

    index = FolderIndex(folder, tmp_path / "index.db")
    tools = Toolbox(folder, index, lambda **_: "", lambda *_: "", repl_enabled=False)
    try:
        assert "debugging zebras" in tools.run("read", {"path": "now.md"})
        assert "zebra" in tools.run("search", {"query": "zebra"})
    finally:
        tools.close()
        index.close()
