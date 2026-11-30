import os
import shutil
import time

import pytest

from core.memory import FolderIndex, HashEmbedder, MemoryFolder
from core.sandbox import SandboxedRepl


def test_the_folder_is_laid_out_and_the_agent_stays_inside_its_own_parts(tmp_path):
    folder = MemoryFolder(tmp_path / "memory")
    assert "journal/YYYY-MM-DD.md" in folder.read("README.md")
    assert {p.name for p in folder.root.iterdir()} >= {"now.md", "user.md", "journal", "topics", "scratch", "log", "sent"}

    assert "wrote now.md" in folder.write("now.md", "Debugging the MLX thread error.")
    folder.write("journal/2026-11-29.md", "## 15:40 MLX crash", append=True)
    folder.write("journal/2026-11-29.md", "## 15:55 Back to notes", append=True)
    assert folder.read("journal/2026-11-29.md") == "## 15:40 MLX crash\n## 15:55 Back to notes"
    assert "journal/2026-11-29.md" in folder.read("journal")  # a directory reads as a listing

    for path in ("../outside.md", "/etc/passwd", "log/2026-11-29/15.md", "sent/x.md", "topics/run.sh"):
        with pytest.raises((ValueError, FileNotFoundError)):
            folder.write(path, "x")
    os.symlink(tmp_path, folder.root / "scratch" / "way-out")
    with pytest.raises(ValueError):
        folder.read("scratch/way-out/secret.md")


def test_the_folder_stays_under_its_cap_by_dropping_the_oldest_log_first(tmp_path):
    folder = MemoryFolder(tmp_path / "memory", cap_bytes=20_000)
    folder.write("topics/keep.md", "the agent's own note")
    for hour in range(12):
        path = folder.log_observation("x" * 2_000, ts=time.mktime((2026, 11, 29, hour, 0, 0, 0, 0, -1)))
        os.utime(path, (hour, hour))  # older hours are older files
        assert folder.size() <= 20_000
    left = sorted(p.name for p in (folder.root / "log").rglob("*.md"))
    assert left and left[-1] == "11.md" and "00.md" not in left
    assert folder.read("topics/keep.md") == "the agent's own note"

    shutil.rmtree(folder.root / "log")
    (folder.root / "log").mkdir()
    folder.write("topics/big.md", "y" * 15_000)
    with pytest.raises(ValueError, match="full"):  # nothing expendable is left to delete
        folder.write("topics/more.md", "z" * 15_000)


def test_search_finds_notes_by_keyword_and_follows_the_files_as_they_change(tmp_path):
    folder = MemoryFolder(tmp_path / "memory")
    index = FolderIndex(folder, tmp_path / "index.db")
    folder.write("topics/mlx-crash.md", "RuntimeError: There is no Stream(gpu, 1) in current thread.\n\nFix: one worker thread.")
    folder.write("topics/power.md", "Low-duty pacing engages the DVFS eco gear and cuts GPU power by 97 percent.")
    folder.log_observation("[OBS 15:40] FakeNotion — Memory Budget\ncontent:\n24 Gated DeltaNet layers")

    hit = index.search("which error mentions the gpu stream thread", k=1)[0]
    assert (hit["path"], hit["line"]) == ("topics/mlx-crash.md", 1)
    assert index.search("DeltaNet layers", k=1)[0]["path"].startswith("log/")

    # A file that only grows has just its new part indexed.
    assert index.refresh() == 0
    folder.log_observation("[OBS 15:41] FakeNotion — Release Checklist\ncontent:\nship on friday")
    assert index.refresh() == 1
    assert index.search("friday", k=1)[0]["line"] == 5

    # A rewritten file is indexed again, and a deleted one is forgotten.
    folder.write("topics/power.md", "Nothing about pacing any more.")
    (folder.root / "topics" / "mlx-crash.md").unlink()
    assert not [h for h in index.search("DVFS eco gear thread Stream", k=5) if h["path"].startswith("topics/")]


def test_dense_search_finds_what_keywords_miss_and_hybrid_keeps_both(tmp_path):
    folder = MemoryFolder(tmp_path / "memory")
    index = FolderIndex(folder, tmp_path / "index.db", embedder=HashEmbedder())
    folder.write("topics/a.md", "The scheduler throttles decoding whenever thermals climb.")
    folder.write("topics/b.md", "Lunch order: two burritos and a lemonade.")

    assert index.search("sheduler", k=1, mode="bm25") == []  # a misspelling matches no keyword
    assert index.search("sheduler", k=1, mode="dense")[0]["path"] == "topics/a.md"
    assert index.search("sheduler", k=1, mode="hybrid")[0]["path"] == "topics/a.md"  # hybrid keeps what either finds

    index.embedder = None  # as when the model is unloaded: every mode falls back to keywords
    assert index.search("burritos", k=1, mode="dense")[0]["path"] == "topics/b.md"


@pytest.fixture
def repl(tmp_path):
    folder = tmp_path / "memory"
    (folder / "log").mkdir(parents=True)
    (tmp_path / "outside.txt").write_text("secret")
    handlers = {"search": lambda query, k, mode: [{"path": "now.md", "text": f"about {query}"}], "subagent": lambda prompt, context: f"{prompt}? {len(context)}"}
    repl = SandboxedRepl(folder, handlers, read_only=("log",), timeout_s=2, memory_limit_bytes=150 << 20)
    yield repl
    repl.close()


@pytest.mark.skipif(not os.path.exists("/usr/bin/sandbox-exec"), reason="needs the macOS sandbox")
def test_the_sandbox_is_a_python_session_confined_to_the_folder(repl, tmp_path):
    assert repl.run("x = 41\nx + 1") == "42"
    assert repl.run("print(x)") == "41"  # variables persist
    assert repl.run("Path('scratch').mkdir(); Path('scratch/a.md').write_text('hi'); sorted(os.listdir('.'))") == "['log', 'scratch']"
    assert (tmp_path / "memory" / "scratch" / "a.md").read_text() == "hi"

    for code in (
        f"open('{tmp_path}/outside.txt').read()",
        f"open('{tmp_path}/new.txt', 'w')",
        "open('log/x.md', 'w')",
        f"os.listdir('{os.path.expanduser('~')}')",
        "import socket; socket.create_connection(('1.1.1.1', 53), timeout=2)",
        "import subprocess; subprocess.run(['/bin/ls'])",
        "os.fork()",
    ):
        assert "PermissionError" in repl.run(code), code
    assert not (tmp_path / "new.txt").exists()
    assert "File too large" in repl.run("open('scratch/big.txt', 'w').write('x' * (20 << 20))")

    # search and subagent are answered by the parent process.
    assert repl.run("search('mlx', k=2)[0]['text']") == "'about mlx'"
    assert repl.run("subagent('why', context='abc')") == "'why? 3'"
    assert "ZeroDivisionError" in repl.run("1/0") and repl.run("x") == "41"  # an error does not end the session


@pytest.mark.skipif(not os.path.exists("/usr/bin/sandbox-exec"), reason="needs the macOS sandbox")
def test_the_sandbox_stops_code_that_runs_too_long_or_takes_too_much_memory(repl):
    repl.run("x = 1")
    assert "ran longer than 2 s" in repl.run("while True: pass")
    assert "NameError" in repl.run("x")  # a new session
    assert "more than 150 MB" in repl.run("b = []\nwhile True: b.append(bytearray(8 << 20) + b'x')", timeout_s=30)
    assert repl.run("1 + 1") == "2"
