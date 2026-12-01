"""SQLite persistence for long-form transcription jobs, chunk checkpoints, and segments."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


class TranscriptStore:
    """Thread-safe SQLite store with WAL mode for incremental chunk checkpointing."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    audio_path TEXT,
                    vocals_path TEXT,
                    bgm_path TEXT,
                    duration_sec REAL DEFAULT 0.0,
                    language TEXT DEFAULT 'auto',
                    detected_language TEXT,
                    model_size TEXT NOT NULL,
                    preset TEXT NOT NULL,
                    strict_zero_drop INTEGER DEFAULT 1,
                    isolate_bgm INTEGER DEFAULT 0,
                    demucs_model TEXT DEFAULT 'htdemucs',
                    detect_gender INTEGER DEFAULT 0,
                    job_type TEXT DEFAULT 'transcribe',
                    status TEXT NOT NULL DEFAULT 'queued',
                    stage TEXT NOT NULL DEFAULT 'queued',
                    progress REAL DEFAULT 0.0,
                    processed_sec REAL DEFAULT 0.0,
                    speed_factor REAL DEFAULT 0.0,
                    eta_sec REAL,
                    total_chunks INTEGER DEFAULT 0,
                    completed_chunks INTEGER DEFAULT 0,
                    error_message TEXT,
                    config_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    start_sec REAL NOT NULL,
                    end_sec REAL NOT NULL,
                    keep_start_sec REAL NOT NULL,
                    keep_end_sec REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    UNIQUE(job_id, chunk_index)
                );

                CREATE TABLE IF NOT EXISTS segments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    segment_index INTEGER NOT NULL,
                    start_sec REAL NOT NULL,
                    end_sec REAL NOT NULL,
                    text TEXT NOT NULL,
                    gender TEXT,
                    words_json TEXT NOT NULL DEFAULT '[]',
                    avg_logprob REAL,
                    no_speech_prob REAL
                );

                CREATE INDEX IF NOT EXISTS idx_segments_job_time
                    ON segments(job_id, start_sec, id);
                CREATE INDEX IF NOT EXISTS idx_chunks_job_idx
                    ON chunks(job_id, chunk_index);
                """
            )
            # Safe migration for existing databases created prior to Demucs support
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(jobs)").fetchall()
            }
            migrations = {
                "vocals_path": "TEXT",
                "bgm_path": "TEXT",
                "isolate_bgm": "INTEGER DEFAULT 0",
                "demucs_model": "TEXT DEFAULT 'htdemucs'",
                "detect_gender": "INTEGER DEFAULT 0",
                "job_type": "TEXT DEFAULT 'transcribe'",
            }
            for col_name, col_type in migrations.items():
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_type}")

            seg_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(segments)").fetchall()
            }
            if "gender" not in seg_cols:
                conn.execute("ALTER TABLE segments ADD COLUMN gender TEXT")

    def create_job(
        self,
        job_id: str,
        filename: str,
        source_path: str,
        language: str,
        model_size: str,
        preset: str,
        strict_zero_drop: bool,
        config: dict[str, Any],
        isolate_bgm: bool = False,
        demucs_model: str = "htdemucs",
        detect_gender: bool = False,
        job_type: str = "transcribe",
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, filename, source_path, language, model_size, preset,
                    strict_zero_drop, isolate_bgm, demucs_model, detect_gender, job_type,
                    status, stage, config_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', 'queued', ?, ?, ?)
                """,
                (
                    job_id,
                    filename,
                    source_path,
                    language,
                    model_size,
                    preset,
                    1 if strict_zero_drop else 0,
                    1 if isolate_bgm else 0,
                    demucs_model,
                    1 if detect_gender else 0,
                    job_type,
                    json.dumps(config),
                    now,
                    now,
                ),
            )
        return self.get_job(job_id)  # type: ignore[return-value]

    def update_job(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = time.time()
        assignments = ", ".join(f"{k} = ?" for k in fields)
        values = list(fields.values()) + [job_id]
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE jobs SET {assignments} WHERE id = ?", values)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return None
            return self._row_to_job(row)

    def list_jobs(self, limit: int = 2000) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._row_to_job(r) for r in rows]

    def delete_job(self, job_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            return cur.rowcount > 0

    def save_chunk_plan(self, job_id: str, chunks: list[dict[str, Any]]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE job_id = ?", (job_id,))
            conn.executemany(
                """
                INSERT INTO chunks (
                    job_id, chunk_index, start_sec, end_sec, keep_start_sec, keep_end_sec, status
                ) VALUES (?, ?, ?, ?, ?, ?, 'pending')
                """,
                [
                    (
                        job_id,
                        c["chunk_index"],
                        c["start_sec"],
                        c["end_sec"],
                        c["keep_start_sec"],
                        c["keep_end_sec"],
                    )
                    for c in chunks
                ],
            )
            conn.execute(
                "UPDATE jobs SET total_chunks = ?, completed_chunks = 0, updated_at = ? WHERE id = ?",
                (len(chunks), time.time(), job_id),
            )

    def get_chunks(self, job_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE job_id = ? ORDER BY chunk_index ASC",
                (job_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def mark_chunk_done(
        self,
        job_id: str,
        chunk_index: int,
        segments: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Atomically persist a chunk's segments and mark the chunk completed."""
        with self._lock, self._connect() as conn:
            conn.execute(
                "DELETE FROM segments WHERE job_id = ? AND chunk_index = ?",
                (job_id, chunk_index),
            )
            inserted: list[dict[str, Any]] = []
            for seg in segments:
                cur = conn.execute(
                    """
                    INSERT INTO segments (
                        job_id, chunk_index, segment_index, start_sec, end_sec,
                        text, gender, words_json, avg_logprob, no_speech_prob
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        chunk_index,
                        seg["segment_index"],
                        seg["start_sec"],
                        seg["end_sec"],
                        seg["text"],
                        seg.get("gender"),
                        json.dumps(seg.get("words", []), ensure_ascii=False),
                        seg.get("avg_logprob"),
                        seg.get("no_speech_prob"),
                    ),
                )
                item = dict(seg)
                item["id"] = cur.lastrowid
                inserted.append(item)

            conn.execute(
                "UPDATE chunks SET status = 'done' WHERE job_id = ? AND chunk_index = ?",
                (job_id, chunk_index),
            )
            return inserted

    def append_segments(
        self,
        job_id: str,
        batch_index: int,
        segments: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Append streamed OCR segments without replacing earlier batches."""
        if not segments:
            return []
        with self._lock, self._connect() as conn:
            inserted: list[dict[str, Any]] = []
            for seg in segments:
                cur = conn.execute(
                    """
                    INSERT INTO segments (
                        job_id, chunk_index, segment_index, start_sec, end_sec,
                        text, words_json, avg_logprob, no_speech_prob
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        batch_index,
                        seg["segment_index"],
                        seg["start_sec"],
                        seg["end_sec"],
                        seg["text"],
                        json.dumps(seg.get("words", []), ensure_ascii=False),
                        seg.get("avg_logprob"),
                        seg.get("no_speech_prob"),
                    ),
                )
                item = dict(seg)
                item["id"] = cur.lastrowid
                inserted.append(item)
            return inserted

    def clear_job_segments(self, job_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM segments WHERE job_id = ?", (job_id,))

    def get_segments(self, job_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM segments WHERE job_id = ? ORDER BY start_sec ASC, id ASC",
                (job_id,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["words"] = json.loads(d.pop("words_json") or "[]")
                out.append(d)
            return out

    def update_segment(
        self,
        job_id: str,
        segment_id: int,
        text: str | None = None,
        start_sec: float | None = None,
        end_sec: float | None = None,
    ) -> dict[str, Any] | None:
        fields: dict[str, Any] = {}
        if text is not None:
            fields["text"] = text
        if start_sec is not None:
            fields["start_sec"] = round(float(start_sec), 3)
        if end_sec is not None:
            fields["end_sec"] = round(float(end_sec), 3)
        if not fields:
            return None

        assignments = ", ".join(f"{k} = ?" for k in fields)
        values = list(fields.values()) + [job_id, segment_id]
        with self._lock, self._connect() as conn:
            conn.execute(
                f"UPDATE segments SET {assignments} WHERE job_id = ? AND id = ?",
                values,
            )
            row = conn.execute(
                "SELECT * FROM segments WHERE job_id = ? AND id = ?",
                (job_id, segment_id),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["words"] = json.loads(d.pop("words_json") or "[]")
            return d

    def reset_incomplete_jobs_on_startup(self) -> None:
        """Mark jobs left in running state by an abrupt shutdown as paused/resumable."""
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'paused', stage = 'paused', updated_at = ?
                WHERE status IN ('running', 'queued', 'extracting')
                """,
                (time.time(),),
            )

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["strict_zero_drop"] = bool(d.get("strict_zero_drop", 1))
        d["isolate_bgm"] = bool(d.get("isolate_bgm", 0))
        d["detect_gender"] = bool(d.get("detect_gender", 0))
        d["config"] = json.loads(d.pop("config_json") or "{}")
        return d
