"""Local SQLite + FTS5 observation store with session coalescing and vector-RAG readiness."""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.env.schema import Observation


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS sessions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    start_ts        REAL NOT NULL,
    end_ts          REAL NOT NULL,
    duration_s      REAL NOT NULL DEFAULT 0.0,
    app_name        TEXT NOT NULL,
    bundle_id       TEXT NOT NULL,
    context_key     TEXT NOT NULL,
    window_title    TEXT NOT NULL,
    obs_count       INTEGER NOT NULL DEFAULT 1,
    summary_snippet TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_sessions_time ON sessions(start_ts, end_ts);
CREATE INDEX IF NOT EXISTS idx_sessions_app ON sessions(app_name);

CREATE TABLE IF NOT EXISTS observations (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                 REAL NOT NULL,
    iso_time           TEXT NOT NULL,
    app_name           TEXT NOT NULL,
    bundle_id          TEXT NOT NULL,
    window_id          INTEGER NOT NULL,
    window_title       TEXT NOT NULL,
    scraper            TEXT NOT NULL,
    extraction_method  TEXT NOT NULL,
    context_key        TEXT NOT NULL,
    structured_json    TEXT NOT NULL,
    text               TEXT NOT NULL,
    delta_text         TEXT NOT NULL,
    dhash              TEXT,
    dhash_distance     INTEGER,
    ocr_confidence     REAL,
    image_path         TEXT,
    image_width        INTEGER NOT NULL DEFAULT 0,
    image_height       INTEGER NOT NULL DEFAULT 0,
    idle_seconds       REAL NOT NULL DEFAULT 0.0,
    char_count         INTEGER NOT NULL DEFAULT 0,
    est_tokens         INTEGER NOT NULL DEFAULT 0,
    capture_ms         REAL NOT NULL DEFAULT 0.0,
    ocr_ms             REAL NOT NULL DEFAULT 0.0,
    total_ms           REAL NOT NULL DEFAULT 0.0,
    is_deduped         INTEGER NOT NULL DEFAULT 0,
    dedup_reason       TEXT,
    redacted_secrets   INTEGER NOT NULL DEFAULT 0,
    session_id         INTEGER REFERENCES sessions(id)
);

CREATE INDEX IF NOT EXISTS idx_obs_ts ON observations(ts);
CREATE INDEX IF NOT EXISTS idx_obs_app ON observations(app_name, ts);
CREATE INDEX IF NOT EXISTS idx_obs_context ON observations(context_key, ts);
CREATE INDEX IF NOT EXISTS idx_obs_session ON observations(session_id);

CREATE VIRTUAL TABLE IF NOT EXISTS observations_fts USING fts5(
    app_name,
    window_title,
    context_key,
    structured_json,
    text,
    content='observations',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS observations_ai AFTER INSERT ON observations BEGIN
    INSERT INTO observations_fts(rowid, app_name, window_title, context_key, structured_json, text)
    VALUES (new.id, new.app_name, new.window_title, new.context_key, new.structured_json, new.text);
END;

CREATE TRIGGER IF NOT EXISTS observations_ad AFTER DELETE ON observations BEGIN
    INSERT INTO observations_fts(observations_fts, rowid, app_name, window_title, context_key, structured_json, text)
    VALUES ('delete', old.id, old.app_name, old.window_title, old.context_key, old.structured_json, old.text);
END;

-- Vector-embedding table ready for local MLX dense retrieval alongside FTS5 BM25.
CREATE TABLE IF NOT EXISTS observation_embeddings (
    obs_id       INTEGER NOT NULL REFERENCES observations(id) ON DELETE CASCADE,
    model_name   TEXT NOT NULL,
    dim          INTEGER NOT NULL,
    vector_blob  BLOB NOT NULL,
    created_at   REAL NOT NULL,
    PRIMARY KEY (obs_id, model_name)
);
"""


class ObservationStore:
    """Durable, locally indexed true history H for StreamingLLM + RLM/RAG."""

    def __init__(self, db_path: str | Path, session_gap_s: float = 45.0) -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.session_gap_s = session_gap_s
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)
        self._migrate_schema()
        self._active_session: dict[str, Any] | None = None

    def _migrate_schema(self) -> None:
        """Add newer columns cleanly to existing history.db files."""
        cols = {row["name"] for row in self.conn.execute("PRAGMA table_info(observations)").fetchall()}
        migrations = [
            ("image_path", "ALTER TABLE observations ADD COLUMN image_path TEXT"),
            ("image_width", "ALTER TABLE observations ADD COLUMN image_width INTEGER NOT NULL DEFAULT 0"),
            ("image_height", "ALTER TABLE observations ADD COLUMN image_height INTEGER NOT NULL DEFAULT 0"),
        ]
        with self.conn:
            for col, stmt in migrations:
                if col not in cols:
                    self.conn.execute(stmt)

    def close(self) -> None:
        self.conn.close()

    def _upsert_session(self, obs: Observation) -> int:
        snippet = (obs.delta_text or obs.text or obs.window_title)[:240].replace("\n", " ")
        cur = self._active_session
        if (
            cur is not None
            and cur["context_key"] == obs.context_key
            and (obs.ts - cur["end_ts"]) <= self.session_gap_s
        ):
            cur["end_ts"] = max(cur["end_ts"], obs.ts)
            cur["duration_s"] = max(0.0, cur["end_ts"] - cur["start_ts"])
            if not obs.is_deduped:
                cur["obs_count"] += 1
            if snippet and not cur["summary_snippet"]:
                cur["summary_snippet"] = snippet
            self.conn.execute(
                """
                UPDATE sessions
                SET end_ts = ?, duration_s = ?, obs_count = ?, summary_snippet = ?
                WHERE id = ?
                """,
                (cur["end_ts"], cur["duration_s"], cur["obs_count"], cur["summary_snippet"], cur["id"]),
            )
            return int(cur["id"])

        cursor = self.conn.execute(
            """
            INSERT INTO sessions (start_ts, end_ts, duration_s, app_name, bundle_id, context_key, window_title, obs_count, summary_snippet)
            VALUES (?, ?, 0.0, ?, ?, ?, ?, ?, ?)
            """,
            (
                obs.ts,
                obs.ts,
                obs.app_name,
                obs.bundle_id,
                obs.context_key,
                obs.window_title,
                0 if obs.is_deduped else 1,
                snippet,
            ),
        )
        sid = int(cursor.lastrowid)
        self._active_session = {
            "id": sid,
            "start_ts": obs.ts,
            "end_ts": obs.ts,
            "duration_s": 0.0,
            "context_key": obs.context_key,
            "obs_count": 0 if obs.is_deduped else 1,
            "summary_snippet": snippet,
        }
        return sid

    def record(self, obs: Observation, *, store_deduped: bool = False) -> Observation:
        """Persist an observation (and update the active session).

        When `obs.is_deduped` is True and `store_deduped` is False, only the
        session duration is extended — keeping the DB lean while preserving accurate
        chronological dwell times.
        """
        with self.conn:
            sid = self._upsert_session(obs)
            obs.session_id = sid
            if obs.is_deduped and not store_deduped:
                return obs

            cursor = self.conn.execute(
                """
                INSERT INTO observations (
                    ts, iso_time, app_name, bundle_id, window_id, window_title,
                    scraper, extraction_method, context_key, structured_json,
                    text, delta_text, dhash, dhash_distance, ocr_confidence,
                    image_path, image_width, image_height,
                    idle_seconds, char_count, est_tokens,
                    capture_ms, ocr_ms, total_ms,
                    is_deduped, dedup_reason, redacted_secrets, session_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    obs.ts,
                    obs.iso_time,
                    obs.app_name,
                    obs.bundle_id,
                    obs.window_id,
                    obs.window_title,
                    obs.scraper,
                    obs.extraction_method,
                    obs.context_key,
                    json.dumps(obs.structured, ensure_ascii=False),
                    obs.text,
                    obs.delta_text,
                    obs.dhash,
                    obs.dhash_distance,
                    obs.ocr_confidence,
                    obs.image_path,
                    obs.image_width,
                    obs.image_height,
                    obs.idle_seconds,
                    obs.char_count,
                    obs.est_tokens,
                    obs.timings.capture_ms,
                    obs.timings.ocr_ms,
                    obs.timings.total_ms,
                    1 if obs.is_deduped else 0,
                    obs.dedup_reason,
                    obs.redacted_secrets,
                    sid,
                ),
            )
            obs.obs_id = int(cursor.lastrowid)
        return obs

    def search_fts(
        self,
        query: str,
        *,
        app: str | None = None,
        since_ts: float | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """BM25-ranked full-text search over stored observations (RAG & RLM primitive)."""
        safe_q = _sanitize_fts_query(query)
        if not safe_q:
            return []
        rows = self._run_fts_query(safe_q, app=app, since_ts=since_ts, limit=limit)
        # If strict implicit-AND returns nothing on a multi-word query, fall back to
        # BM25-ranked OR so documents matching the most terms surface cleanly.
        if not rows and " OR " not in safe_q and len(safe_q.split()) > 1:
            or_q = _sanitize_fts_query(query, join_or=True)
            if or_q and or_q != safe_q:
                rows = self._run_fts_query(or_q, app=app, since_ts=since_ts, limit=limit)
        return rows

    def _run_fts_query(
        self,
        safe_q: str,
        *,
        app: str | None,
        since_ts: float | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        clauses = ["observations_fts MATCH ?"]
        params: list[Any] = [safe_q]
        if app:
            clauses.append("o.app_name LIKE ?")
            params.append(f"%{app}%")
        if since_ts is not None:
            clauses.append("o.ts >= ?")
            params.append(since_ts)
        params.append(limit)

        sql = f"""
            SELECT
                o.id, o.ts, o.iso_time, o.app_name, o.window_title,
                o.scraper, o.extraction_method, o.context_key,
                o.structured_json, o.image_path, o.est_tokens, o.session_id,
                bm25(observations_fts) AS rank,
                snippet(observations_fts, 4, '[', ']', '...', 24) AS snippet
            FROM observations_fts
            JOIN observations o ON o.id = observations_fts.rowid
            WHERE {' AND '.join(clauses)}
            ORDER BY rank ASC, o.ts DESC
            LIMIT ?
        """
        rows = self.conn.execute(sql, params).fetchall()
        return [_row_to_dict(r) for r in rows]

    def recent(self, *, minutes: float | None = 30.0, limit: int = 20, app: str | None = None) -> list[dict[str, Any]]:
        clauses = ["1=1"]
        params: list[Any] = []
        if minutes is not None:
            clauses.append("ts >= ?")
            params.append(time.time() - minutes * 60.0)
        if app:
            clauses.append("app_name LIKE ?")
            params.append(f"%{app}%")
        params.append(limit)
        sql = f"""
            SELECT id, ts, iso_time, app_name, bundle_id, window_title,
                   scraper, extraction_method, context_key, structured_json,
                   text, delta_text, image_path, image_width, image_height,
                   est_tokens, total_ms, session_id
            FROM observations
            WHERE {' AND '.join(clauses)}
            ORDER BY ts DESC
            LIMIT ?
        """
        rows = self.conn.execute(sql, params).fetchall()
        return [_row_to_dict(r) for r in reversed(rows)]

    def recent_images(self, *, limit: int = 5, app: str | None = None) -> list[dict[str, Any]]:
        """Return the latest stored observations that have an associated screenshot on disk."""
        clauses = ["image_path IS NOT NULL", "image_path != ''"]
        params: list[Any] = []
        if app:
            clauses.append("app_name LIKE ?")
            params.append(f"%{app}%")
        params.append(limit)
        sql = f"""
            SELECT id, ts, iso_time, app_name, window_title, context_key,
                   image_path, image_width, image_height, session_id
            FROM observations
            WHERE {' AND '.join(clauses)}
            ORDER BY ts DESC
            LIMIT ?
        """
        rows = self.conn.execute(sql, params).fetchall()
        return [_row_to_dict(r) for r in reversed(rows)]

    def get_observation(self, obs_id: int) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM observations WHERE id = ?", (obs_id,)).fetchone()
        return _row_to_dict(row) if row else None

    def timeline(self, *, since_ts: float | None = None, limit: int = 50) -> list[dict[str, Any]]:
        clauses = ["1=1"]
        params: list[Any] = []
        if since_ts is not None:
            clauses.append("end_ts >= ?")
            params.append(since_ts)
        params.append(limit)
        rows = self.conn.execute(
            f"""
            SELECT id, start_ts, end_ts, duration_s, app_name, bundle_id,
                   context_key, window_title, obs_count, summary_snippet
            FROM sessions
            WHERE {' AND '.join(clauses)}
            ORDER BY start_ts DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        out = []
        for r in reversed(rows):
            d = dict(r)
            d["start_iso"] = datetime.fromtimestamp(d["start_ts"], tz=timezone.utc).astimezone().strftime("%H:%M:%S")
            d["end_iso"] = datetime.fromtimestamp(d["end_ts"], tz=timezone.utc).astimezone().strftime("%H:%M:%S")
            out.append(d)
        return out

    def app_breakdown(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT app_name,
                   COUNT(*) AS sessions,
                   ROUND(SUM(duration_s), 1) AS total_seconds,
                   SUM(obs_count) AS observations
            FROM sessions
            GROUP BY app_name
            ORDER BY total_seconds DESC, observations DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def export_jsonl(self, out_path: str | Path) -> int:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = self.conn.execute("SELECT * FROM observations ORDER BY ts ASC").fetchall()
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(_row_to_dict(r), ensure_ascii=False) + "\n")
        return len(rows)

    def stats(self) -> dict[str, Any]:
        obs_row = self.conn.execute(
            """
            SELECT COUNT(*) AS n_obs,
                   COALESCE(SUM(char_count), 0) AS total_chars,
                   COALESCE(SUM(est_tokens), 0) AS total_est_tokens,
                   COALESCE(AVG(total_ms), 0) AS avg_total_ms,
                   COALESCE(AVG(ocr_ms), 0) AS avg_ocr_ms
            FROM observations
            """
        ).fetchone()
        sess_row = self.conn.execute("SELECT COUNT(*) AS n_sessions FROM sessions").fetchone()
        size_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "db_path": str(self.db_path),
            "db_size_bytes": size_bytes,
            "observations": int(obs_row["n_obs"]),
            "sessions": int(sess_row["n_sessions"]),
            "total_chars": int(obs_row["total_chars"]),
            "total_est_tokens": int(obs_row["total_est_tokens"]),
            "avg_total_ms": round(float(obs_row["avg_total_ms"]), 2),
            "avg_ocr_ms": round(float(obs_row["avg_ocr_ms"]), 2),
            "apps": self.app_breakdown(),
        }


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    if "structured_json" in d and isinstance(d["structured_json"], str):
        try:
            d["structured"] = json.loads(d["structured_json"])
        except json.JSONDecodeError:
            d["structured"] = {}
    return d


def _sanitize_fts_query(query: str, *, join_or: bool = False) -> str:
    raw_tokens = query.split()
    out: list[str] = []
    for raw in raw_tokens:
        if not join_or and raw == "OR":
            # Only emit OR between two real terms (never leading/trailing/duplicate)
            if out and out[-1] != "OR":
                out.append("OR")
            continue
        t = raw.strip('"\'()*:^')
        if not t or (join_or and t == "OR"):
            continue
        out.append(f'"{t}"')
    while out and out[-1] == "OR":
        out.pop()
    return (" OR ".join(out)) if join_or else (" ".join(out))
