"""SQLite response cache so re-runs are free, resumable and reproducible."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path


class Cache:
    def __init__(self, path: str | Path | None):
        self.path = str(path) if path else ":memory:"
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
            self._db.commit()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(*parts) -> str:
        h = hashlib.sha256()
        for p in parts:
            h.update(str(p).encode("utf-8"))
            h.update(b"\x1f")
        return h.hexdigest()

    def get(self, k: str):
        with self._lock:
            row = self._db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
            if row:
                self.hits += 1
                return json.loads(row[0])
            self.misses += 1
            return None

    def put(self, k: str, value) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO kv(k, v) VALUES(?, ?)", (k, json.dumps(value)))
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()
