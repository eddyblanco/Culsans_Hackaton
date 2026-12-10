"""Cache SQLite de consultas bibliograficas: clave = DOI o hash de la consulta, TTL 30 dias, tope 500 MB (LRU)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

TTL_SECONDS = 30 * 24 * 3600
MAX_BYTES = 500 * 1024 * 1024


def default_cache_path() -> Path:
    return Path.home() / ".cache" / "culsans" / "bib_cache.sqlite"


def query_key(method: str, url: str, params: dict[str, Any] | None = None) -> str:
    blob = json.dumps([method, url, sorted((params or {}).items())], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


class BibCache:
    def __init__(self, path: Path | str | None = None, ttl: float = TTL_SECONDS, max_bytes: int = MAX_BYTES) -> None:
        self.path = Path(path) if path else default_cache_path()
        self.ttl, self.max_bytes = ttl, max_bytes
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path))
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v BLOB NOT NULL, created REAL NOT NULL, "
            "accessed REAL NOT NULL, size INTEGER NOT NULL)")
        self._db.commit()

    def get(self, key: str, now: float | None = None) -> bytes | None:
        now = time.time() if now is None else now
        row = self._db.execute("SELECT v, created FROM cache WHERE k=?", (key,)).fetchone()
        if row is None:
            return None
        if now - row[1] > self.ttl:
            self._db.execute("DELETE FROM cache WHERE k=?", (key,))
            self._db.commit()
            return None
        self._db.execute("UPDATE cache SET accessed=? WHERE k=?", (now, key))
        self._db.commit()
        return bytes(row[0])

    def set(self, key: str, value: bytes, now: float | None = None) -> None:
        now = time.time() if now is None else now
        self._db.execute("INSERT OR REPLACE INTO cache (k, v, created, accessed, size) VALUES (?,?,?,?,?)",
                         (key, value, now, now, len(value)))
        self._db.commit()
        self._evict()

    def total_bytes(self) -> int:
        return int(self._db.execute("SELECT COALESCE(SUM(size),0) FROM cache").fetchone()[0])

    def _evict(self) -> None:
        total = self.total_bytes()
        if total <= self.max_bytes:
            return
        for k, size in self._db.execute("SELECT k, size FROM cache ORDER BY accessed ASC").fetchall():  # LRU
            self._db.execute("DELETE FROM cache WHERE k=?", (k,))
            total -= size
            if total <= self.max_bytes:
                break
        self._db.commit()

    def close(self) -> None:
        self._db.close()
