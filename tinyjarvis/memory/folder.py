"""The folder the agent keeps its memory in."""

import os
import time
from pathlib import Path

from tinyjarvis.prompts import load_prompt

DEFAULT_ROOT = Path.home() / ".tinyjarvis" / "memory"
DEFAULT_CAP_BYTES = 512 << 20
ENVIRONMENT_ONLY = ("log", "sent", "screenshots")
EXPENDABLE = ("screenshots", "log", "scratch")
TEXT_SUFFIXES = {".md", ".txt", ".json", ".csv", ".svg"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
MAX_FILE_BYTES = 1 << 20


class MemoryFolder:
    def __init__(self, root: str | Path = DEFAULT_ROOT, cap_bytes: int = DEFAULT_CAP_BYTES):
        self.root = Path(root).expanduser().resolve()
        self.cap_bytes = cap_bytes
        for name in ("journal", "topics", "scratch", "log", "sent", "screenshots"):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        for name, text in (("README.md", load_prompt("memory_layout")), ("now.md", ""), ("user.md", "")):
            if not (self.root / name).exists():
                (self.root / name).write_text(text + "\n" if text else "")


    def path(self, relative: str) -> Path:
        path = (self.root / str(relative).strip().lstrip("/")).resolve()
        if path != self.root and self.root not in path.parents:
            raise ValueError(f"{relative} is outside the memory folder")
        return path

    def relative_path(self, path: str | Path) -> str | None:
        try:
            return str(Path(path).expanduser().resolve().relative_to(self.root))
        except ValueError:
            return None

    def read(self, relative: str, start: int = 1, max_chars: int = 3000) -> str:
        path = self.path(relative)
        if path.is_dir():
            return self.listing(relative)
        if not path.exists():
            raise FileNotFoundError(f"there is no {str(relative).strip()} yet")
        if path.suffix.lower() in IMAGE_SUFFIXES:
            return f"(binary image file {path.relative_to(self.root)}, {path.stat().st_size} bytes; use view_image to inspect)"
        lines = path.read_text(errors="replace").splitlines()
        text = "\n".join(lines[max(0, start - 1) :])
        if len(text) <= max_chars:
            return text or "(empty)"
        shown = text[:max_chars].count("\n")
        return f"{text[:max_chars]}\n... [{len(lines)} lines; continue with start={start + shown}]"

    def write(self, relative: str, text: str, append: bool = False) -> str:
        path = self.path(relative)
        inside = path.relative_to(self.root)
        if not inside.parts or inside.parts[0] in ENVIRONMENT_ONLY:
            raise ValueError(f"{relative} is written by the environment and is read-only")
        if path.suffix not in TEXT_SUFFIXES:
            raise ValueError(f"only text files can be written: {', '.join(sorted(TEXT_SUFFIXES))}")
        append = append or inside.parts[0] == "journal"
        old = path.stat().st_size if path.exists() else 0
        new = old + len(text.encode()) + 1 if append else len(text.encode()) + 1
        if new > MAX_FILE_BYTES:
            raise ValueError(f"{relative} would be over {MAX_FILE_BYTES >> 10} KB; split it into smaller notes")
        self.trim(room=new - old)
        if self.size() + new - old > self.cap_bytes:
            raise ValueError("the memory folder is full; delete or shorten notes first")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a" if append else "w") as file:
            file.write(text.rstrip("\n") + "\n")
        return f"{'appended to' if append else 'wrote'} {inside} ({path.stat().st_size} bytes)"

    def listing(self, relative: str = "", limit: int = 60) -> str:
        top = self.path(relative)
        files = sorted((p for p in top.rglob("*") if p.is_file()), key=lambda p: -p.stat().st_mtime)
        lines = [f"{p.relative_to(self.root)}  {p.stat().st_size} bytes" for p in files[:limit]]
        if len(files) > limit:
            lines.append(f"... and {len(files) - limit} older files")
        return "\n".join(lines) or "(no files)"


    def log_observation(self, text: str, ts: float | None = None) -> Path:
        return self._append("log", time.strftime("%Y-%m-%d/%H.md", time.localtime(ts)), text)

    def record_sent(self, text: str, ts: float | None = None) -> Path:
        return self._append("sent", time.strftime("%Y-%m-%d.md", time.localtime(ts)), text)

    def add_to_journal(self, line: str, ts: float | None = None) -> str:
        when = time.localtime(ts)
        return self.write(time.strftime("journal/%Y-%m-%d.md", when), f"- {time.strftime('%H:%M', when)} {line.strip()}", append=True)

    def _append(self, area: str, name: str, text: str) -> Path:
        path = self.root / area / name
        path.parent.mkdir(parents=True, exist_ok=True)
        self.trim(room=len(text.encode()) + 2)
        with path.open("a") as file:
            file.write(text.strip() + "\n\n")
        return path


    def files(self):
        for directory, _, names in os.walk(self.root):
            for name in names:
                path = Path(directory, name)
                if not path.is_symlink():
                    yield path

    def size(self) -> int:
        return sum(p.stat().st_size for p in self.files())

    def trim(self, room: int = 0) -> list[str]:
        size = self.size()
        if size + room <= self.cap_bytes:
            return []
        deleted, target = [], int(self.cap_bytes * 0.9) - room
        for area in EXPENDABLE:
            for path in sorted((self.root / area).rglob("*"), key=lambda p: p.stat().st_mtime):
                if size <= target:
                    return deleted
                if path.is_file():
                    size -= path.stat().st_size
                    path.unlink()
                    deleted.append(str(path.relative_to(self.root)))
        return deleted
