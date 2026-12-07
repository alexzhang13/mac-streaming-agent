"""Search over the memory folder: BM25, dense vectors, and the two combined."""

import hashlib
import re
import sqlite3
from pathlib import Path

import numpy as np

from tinyjarvis.memory.folder import IMAGE_SUFFIXES, MemoryFolder

CHUNK_CHARS = 800
MAX_INDEXED_BYTES = 4 << 20
DENSE_SCAN = 50_000

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER, indexed INTEGER, head TEXT);
CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, path TEXT, line INTEGER, text TEXT, vector BLOB);
CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, content='chunks', content_rowid='id', tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
"""


def chunks_of(text: str, first_line: int = 1):
    line, start, held = first_line, first_line, []
    for paragraph in re.split(r"(\n\s*\n)", text):
        if paragraph.strip():
            if held and sum(map(len, held)) + len(paragraph) > CHUNK_CHARS:
                yield start, "\n\n".join(held)
                held = []
            if not held:
                start = line
            held += [paragraph[i : i + 2 * CHUNK_CHARS].strip() for i in range(0, len(paragraph), 2 * CHUNK_CHARS)]
        line += paragraph.count("\n")
    if held:
        yield start, "\n\n".join(held)


class FolderIndex:
    def __init__(self, folder: MemoryFolder, db_path: str | Path, embedder=None):
        self.folder, self._embedder = folder, None
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(db_path))
        self.db.executescript(SCHEMA)
        self.embedder = embedder

    @property
    def embedder(self):
        return self._embedder

    @embedder.setter
    def embedder(self, embedder):
        self._embedder = embedder
        if embedder is None:
            return
        saved = self.db.execute("SELECT value FROM meta WHERE key='embedder'").fetchone()
        if saved is None or saved[0] != embedder.name:
            self.db.execute("UPDATE chunks SET vector=NULL")
            self.db.execute("INSERT OR REPLACE INTO meta VALUES ('embedder', ?)", (embedder.name,))
            self.db.commit()

    def close(self):
        self.db.close()

    def refresh(self, embed_limit: int = 256) -> int:
        known = {row[0]: row[1:] for row in self.db.execute("SELECT path, size, mtime_ns, indexed, head FROM files")}
        added, seen = 0, set()
        for path in self.folder.files():
            name, stat = str(path.relative_to(self.folder.root)), path.stat()
            seen.add(name)
            was = known.get(name)
            unchanged = was and was[:2] == (stat.st_size, stat.st_mtime_ns)
            if (
                unchanged
                or stat.st_size > MAX_INDEXED_BYTES
                or name == "README.md"
                or path.suffix.lower() in IMAGE_SUFFIXES
            ):
                continue
            data = path.read_bytes()
            grew = was and len(data) >= was[2] and hashlib.sha1(data[: was[2]]).hexdigest() == was[3]
            start = was[2] if grew else 0
            if not grew:
                self.db.execute("DELETE FROM chunks WHERE path=?", (name,))
            first_line = data[:start].count(b"\n") + 1
            for line, text in chunks_of(data[start:].decode(errors="replace"), first_line):
                self.db.execute("INSERT INTO chunks(path, line, text) VALUES (?, ?, ?)", (name, line, text))
                added += 1
            self.db.execute(
                "INSERT OR REPLACE INTO files VALUES (?, ?, ?, ?, ?)",
                (name, stat.st_size, stat.st_mtime_ns, len(data), hashlib.sha1(data).hexdigest()),
            )
        for name in known.keys() - seen:
            self.db.execute("DELETE FROM chunks WHERE path=?", (name,))
            self.db.execute("DELETE FROM files WHERE path=?", (name,))
        if self._embedder is not None:
            rows = self.db.execute(
                "SELECT id, text FROM chunks WHERE vector IS NULL ORDER BY id DESC LIMIT ?", (embed_limit,)
            ).fetchall()
            if rows:
                vectors = self._embedder([text for _, text in rows]).astype(np.float16)
                self.db.executemany(
                    "UPDATE chunks SET vector=? WHERE id=?", [(v.tobytes(), i) for v, (i, _) in zip(vectors, rows)]
                )
        self.db.commit()
        return added

    def search(self, query: str, k: int = 5, mode: str = "hybrid", *, chronological: bool = False) -> list[dict]:
        self.refresh()
        rankings = []
        if mode in ("bm25", "hybrid") or self._embedder is None:
            rankings.append(self._bm25(query, 6 * k))
        if mode in ("dense", "hybrid") and self._embedder is not None:
            rankings.append(self._dense(query, 6 * k))
        scores: dict[int, float] = {}
        for ranking in rankings:
            for rank, chunk in enumerate(ranking):
                scores[chunk] = scores.get(chunk, 0.0) + 1.0 / (60 + rank)
        best = sorted(scores, key=scores.get, reverse=True)[:k]
        if not best:
            return []
        rows = {
            row[0]: row
            for row in self.db.execute(
                f"SELECT id, path, line, text FROM chunks WHERE id IN ({','.join('?' * len(best))})", best
            )
        }
        hits = [
            {"path": rows[i][1], "line": rows[i][2], "text": rows[i][3], "score": round(scores[i], 4)}
            for i in best
            if i in rows
        ]
        if chronological:
            hits.sort(key=lambda h: (h["path"], h["line"]))
        return hits

    def timeline(self, limit: int = 30) -> list[dict]:
        self.refresh()
        rows = self.db.execute(
            """
            SELECT path, line, text FROM chunks
            WHERE path LIKE 'log/%' OR path LIKE 'journal/%'
            ORDER BY path DESC, line DESC
            LIMIT ?
            """,
            (max(1, int(limit)),),
        ).fetchall()
        out = []
        for path, line, text in reversed(rows):
            first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
            out.append({"path": path, "line": line, "summary": first_line[:160]})
        return out

    def _bm25(self, query: str, limit: int) -> list[int]:
        words = dict.fromkeys(re.findall(r"\w{2,}", query.lower()))
        if not words:
            return []
        match = " OR ".join(f'"{word}"' for word in words)
        rows = self.db.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?", (match, limit)
        )
        return [row[0] for row in rows]

    def _dense(self, query: str, limit: int) -> list[int]:
        rows = self.db.execute(
            "SELECT id, vector FROM chunks WHERE vector IS NOT NULL ORDER BY id DESC LIMIT ?", (DENSE_SCAN,)
        ).fetchall()
        if not rows:
            return []
        matrix = np.frombuffer(b"".join(v for _, v in rows), np.float16).reshape(len(rows), -1).astype(np.float32)
        order = np.argsort(-(matrix @ self._embedder([query])[0]))[:limit]
        return [rows[i][0] for i in order]
