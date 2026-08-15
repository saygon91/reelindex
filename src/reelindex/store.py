# src/reelindex/store.py
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS media (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    sha1 TEXT NOT NULL,
    duration_probed_s REAL NOT NULL,
    duration_decoded_s REAL,
    codec TEXT, w INTEGER, h INTEGER, fps REAL,
    created_at TEXT, gps_lat REAL, gps_lon REAL,
    proxy_path TEXT, audio_path TEXT,
    has_audio INTEGER,
    has_speech INTEGER,
    flags TEXT
);
CREATE TABLE IF NOT EXISTS shots (
    id INTEGER PRIMARY KEY,
    media_id INTEGER NOT NULL REFERENCES media(id),
    start_s REAL NOT NULL, end_s REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY,
    media_id INTEGER NOT NULL REFERENCES media(id),
    shot_id INTEGER REFERENCES shots(id),
    t_s REAL NOT NULL,
    blur REAL, brightness REAL, contrast REAL, clipped REAL, motion REAL,
    emb_idx INTEGER
);
CREATE TABLE IF NOT EXISTS speech (
    id INTEGER PRIMARY KEY,
    media_id INTEGER NOT NULL REFERENCES media(id),
    start_s REAL NOT NULL, end_s REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS transcript (
    id INTEGER PRIMARY KEY,
    media_id INTEGER NOT NULL REFERENCES media(id),
    start_s REAL NOT NULL, end_s REAL NOT NULL,
    text TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS transcript_fts
    USING fts5(text, content='transcript', content_rowid='id');
CREATE TABLE IF NOT EXISTS jobs (
    media_id INTEGER NOT NULL REFERENCES media(id),
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (media_id, stage)
);
CREATE INDEX IF NOT EXISTS idx_frames_media ON frames(media_id);
CREATE INDEX IF NOT EXISTS idx_frames_shot ON frames(shot_id);
CREATE INDEX IF NOT EXISTS idx_shots_media ON shots(media_id);
"""


class Store:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    @classmethod
    def connect(cls, path: str | Path) -> "Store":
        conn = sqlite3.connect(str(path))
        conn.row_factory = sqlite3.Row
        conn.executescript(SCHEMA)
        conn.commit()
        return cls(conn)

    def add_media(self, **fields) -> int:
        cols = ", ".join(fields)
        marks = ", ".join("?" for _ in fields)
        cur = self.conn.execute(
            f"INSERT OR IGNORE INTO media ({cols}) VALUES ({marks})",
            tuple(fields.values()),
        )
        self.conn.commit()
        if cur.lastrowid and cur.rowcount:
            return cur.lastrowid
        row = self.conn.execute(
            "SELECT id FROM media WHERE path = ?", (fields["path"],)
        ).fetchone()
        return row["id"]

    def get_media(self, media_id: int) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM media WHERE id = ?", (media_id,)
        ).fetchone()
        return dict(row) if row else None

    def list_media(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM media ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def update_media(self, media_id: int, **fields) -> None:
        sets = ", ".join(f"{k} = ?" for k in fields)
        self.conn.execute(
            f"UPDATE media SET {sets} WHERE id = ?",
            (*fields.values(), media_id),
        )
        self.conn.commit()

    def set_job(self, media_id: int, stage: str, status: str,
                error: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO jobs (media_id, stage, status, error) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(media_id, stage) DO UPDATE SET "
            "status = excluded.status, error = excluded.error, "
            "updated_at = CURRENT_TIMESTAMP",
            (media_id, stage, status, error),
        )
        self.conn.commit()

    def job_status(self, media_id: int, stage: str) -> str | None:
        row = self.conn.execute(
            "SELECT status FROM jobs WHERE media_id = ? AND stage = ?",
            (media_id, stage),
        ).fetchone()
        return row["status"] if row else None

    def close(self) -> None:
        self.conn.close()
