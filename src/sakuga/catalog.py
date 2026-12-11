"""SQLite catalog keyed by content hash. Thread-safe (single connection + lock), WAL mode."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS files (
  path TEXT PRIMARY KEY, hash TEXT NOT NULL, size INTEGER, mtime_ns INTEGER,
  dev INTEGER, ino INTEGER, last_seen TEXT, missing INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS files_hash ON files(hash);
CREATE TABLE IF NOT EXISTS assets (
  hash TEXT PRIMARY KEY, path TEXT NOT NULL, ext TEXT, media TEXT, kind TEXT,
  parent_hash TEXT, companion_hash TEXT,
  width INTEGER, height INTEGER, rotation INTEGER,
  duration REAL, fps REAL, capture_fps REAL, frames INTEGER,
  vcodec TEXT, pix_fmt TEXT, bit_depth INTEGER,
  color_primaries TEXT, color_transfer TEXT, color_space TEXT, color_range TEXT,
  hdr TEXT, log_profile TEXT, dovi_profile INTEGER, has_audio INTEGER, timecode TEXT,
  make TEXT, model TEXT, lens TEXT, software TEXT, content_id TEXT, burst_id TEXT,
  time_utc TEXT, tz_offset_min INTEGER, tz_name TEXT, tz_source TEXT, time_local TEXT,
  lat REAL, lon REAL, alt REAL, gps_source TEXT, gps_gap_s REAL,
  is_slomo INTEGER DEFAULT 0, exclude_reason TEXT,
  meta_json TEXT, probe_json TEXT, ingested_at TEXT, updated_at TEXT
);
CREATE INDEX IF NOT EXISTS assets_time ON assets(time_utc);
CREATE TABLE IF NOT EXISTS metrics (
  hash TEXT PRIMARY KEY, version INTEGER, sharpness REAL, brightness REAL, clip_low REAL,
  clip_high REAL, phash TEXT, motion REAL, shake REAL, dup_group TEXT, dup_rank INTEGER, json TEXT
);
CREATE TABLE IF NOT EXISTS shots (
  hash TEXT, idx INTEGER, start REAL, "end" REAL, motion REAL, shake REAL, pan REAL,
  quality REAL, win_start REAL, win_end REAL, json TEXT, PRIMARY KEY (hash, idx)
);
CREATE TABLE IF NOT EXISTS tags (
  hash TEXT, shot INTEGER, model TEXT, prompt_version TEXT, json TEXT, created_at TEXT,
  PRIMARY KEY (hash, shot, model, prompt_version)
);
CREATE TABLE IF NOT EXISTS places (
  hash TEXT PRIMARY KEY, version TEXT, landmark TEXT, landmark_kind TEXT, landmark_m REAL,
  neighborhood TEXT, city TEXT, prefecture TEXT, country TEXT, country_code TEXT, json TEXT
);
CREATE TABLE IF NOT EXISTS events (
  id TEXT PRIMARY KEY, trip INTEGER, day TEXT, day_index INTEGER, idx INTEGER,
  start_utc TEXT, end_utc TEXT, lat REAL, lon REAL, place TEXT, city TEXT,
  name TEXT, day_name TEXT, json TEXT
);
CREATE TABLE IF NOT EXISTS asset_events (hash TEXT PRIMARY KEY, event_id TEXT);
CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, model TEXT, json TEXT, created_at TEXT);
"""


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Catalog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False, timeout=60)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(SCHEMA)
        self.conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),)
        )
        self.conn.commit()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # Generic ------------------------------------------------------------------------------
    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.conn.execute(sql, tuple(params))
            self.conn.commit()
            return cur

    def executemany(self, sql: str, rows: Iterable[Iterable[Any]]) -> None:
        with self._lock:
            self.conn.executemany(sql, [tuple(r) for r in rows])
            self.conn.commit()

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, tuple(params)).fetchall()]

    def one(self, sql: str, params: Iterable[Any] = ()) -> dict | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def upsert(self, table: str, row: dict, key: str | tuple[str, ...] = "hash") -> None:
        cols = list(row.keys())
        keys = (key,) if isinstance(key, str) else key
        updates = ", ".join(f'"{c}"=excluded."{c}"' for c in cols if c not in keys)
        sql = (
            f'INSERT INTO {table} ({", ".join(chr(34) + c + chr(34) for c in cols)}) '
            f'VALUES ({", ".join("?" for _ in cols)}) '
            f'ON CONFLICT ({", ".join(keys)}) DO ' + (f"UPDATE SET {updates}" if updates else "NOTHING")
        )
        self.execute(sql, [row[c] for c in cols])

    # Files --------------------------------------------------------------------------------
    def file_entry(self, path: str) -> dict | None:
        return self.one("SELECT * FROM files WHERE path=?", (path,))

    # Assets -------------------------------------------------------------------------------
    def asset(self, h: str) -> dict | None:
        return self.one("SELECT * FROM assets WHERE hash=?", (h,))

    def assets(self, where: str = "1=1", params: Iterable[Any] = ()) -> list[dict]:
        return self.query(f"SELECT * FROM assets WHERE {where} ORDER BY time_utc, path", params)

    def usable_assets(self) -> list[dict]:
        """Assets eligible for organizing and reels (live motion companions are folded in)."""
        return self.assets("kind IN ('photo','video') AND exclude_reason IS NULL")

    # Tags ---------------------------------------------------------------------------------
    def get_tag(self, h: str, shot: int, model: str, prompt_version: str) -> dict | None:
        r = self.one(
            "SELECT json FROM tags WHERE hash=? AND shot=? AND model=? AND prompt_version=?",
            (h, shot, model, prompt_version),
        )
        return json.loads(r["json"]) if r else None

    def put_tag(self, h: str, shot: int, model: str, prompt_version: str, data: dict) -> None:
        self.upsert(
            "tags",
            {"hash": h, "shot": shot, "model": model, "prompt_version": prompt_version,
             "json": json.dumps(data, ensure_ascii=False), "created_at": now_iso()},
            key=("hash", "shot", "model", "prompt_version"),
        )

    def latest_tags(self, h: str) -> dict[int, dict]:
        """Most recent tag per shot for an asset (any model / prompt version)."""
        rows = self.query("SELECT shot, json FROM tags WHERE hash=? ORDER BY created_at", (h,))
        return {r["shot"]: json.loads(r["json"]) for r in rows}

    def all_latest_tags(self) -> dict[str, dict[int, dict]]:
        out: dict[str, dict[int, dict]] = {}
        for r in self.query("SELECT hash, shot, json FROM tags ORDER BY created_at"):
            out.setdefault(r["hash"], {})[r["shot"]] = json.loads(r["json"])
        return out

    # LLM cache ----------------------------------------------------------------------------
    def cache_get(self, key: str) -> Any | None:
        r = self.one("SELECT json FROM llm_cache WHERE key=?", (key,))
        return json.loads(r["json"]) if r else None

    def cache_put(self, key: str, model: str, data: Any) -> None:
        self.upsert("llm_cache", {"key": key, "model": model, "json": json.dumps(data, ensure_ascii=False),
                                  "created_at": now_iso()}, key="key")

    # Misc ---------------------------------------------------------------------------------
    def shots(self, h: str) -> list[dict]:
        return self.query('SELECT * FROM shots WHERE hash=? ORDER BY idx', (h,))

    def metrics(self, h: str) -> dict | None:
        return self.one("SELECT * FROM metrics WHERE hash=?", (h,))

    def place(self, h: str) -> dict | None:
        return self.one("SELECT * FROM places WHERE hash=?", (h,))

    def stats(self) -> dict[str, Any]:
        q = self.query
        return {
            "files": q("SELECT COUNT(*) n FROM files WHERE missing=0")[0]["n"],
            "assets_by_kind": {r["kind"]: r["n"] for r in q("SELECT kind, COUNT(*) n FROM assets GROUP BY kind")},
            "with_gps": q("SELECT COUNT(*) n FROM assets WHERE lat IS NOT NULL")[0]["n"],
            "gps_interpolated": q("SELECT COUNT(*) n FROM assets WHERE gps_source='interpolated'")[0]["n"],
            "analyzed": q("SELECT COUNT(*) n FROM metrics")[0]["n"],
            "shots": q("SELECT COUNT(*) n FROM shots")[0]["n"],
            "tagged": q("SELECT COUNT(DISTINCT hash) n FROM tags")[0]["n"],
            "placed": q("SELECT COUNT(*) n FROM places")[0]["n"],
            "events": q("SELECT COUNT(*) n FROM events")[0]["n"],
        }
