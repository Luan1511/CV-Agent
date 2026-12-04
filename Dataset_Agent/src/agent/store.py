"""Durable state of agent runs: SQLite (WAL) for records, content-addressed JPEG files for photos.

Everything the runner needs to resume after a restart is here: the run spec and state, each
source's cursor, every admitted or rejected photo and the event log shown in the UI.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, requirement_id TEXT, name TEXT NOT NULL, status TEXT NOT NULL,
  spec TEXT NOT NULL, config TEXT NOT NULL, state TEXT NOT NULL DEFAULT '{}',
  error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS run_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, ts TEXT NOT NULL,
  kind TEXT NOT NULL, message TEXT NOT NULL, data TEXT NOT NULL DEFAULT '{}');
CREATE INDEX IF NOT EXISTS run_events_run ON run_events(run_id, id);
CREATE TABLE IF NOT EXISTS run_sources (
  run_id TEXT NOT NULL, key TEXT NOT NULL, rank INTEGER NOT NULL, status TEXT NOT NULL,
  card TEXT NOT NULL, candidate TEXT NOT NULL, cursor TEXT, fetched INTEGER NOT NULL DEFAULT 0,
  accepted INTEGER NOT NULL DEFAULT 0, rejected INTEGER NOT NULL DEFAULT 0, note TEXT NOT NULL DEFAULT '',
  PRIMARY KEY (run_id, key));
CREATE TABLE IF NOT EXISTS run_items (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, sha TEXT NOT NULL, source_key TEXT NOT NULL,
  ref TEXT NOT NULL, path TEXT, width INTEGER, height INTEGER, boxes TEXT NOT NULL DEFAULT '[]',
  class_label TEXT, classes TEXT NOT NULL DEFAULT '[]', label_method TEXT NOT NULL, status TEXT NOT NULL,
  reason TEXT NOT NULL DEFAULT '', disagreement REAL, phash INTEGER, license TEXT, origin_url TEXT,
  detail TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL, reviewed_at TEXT,
  UNIQUE (run_id, sha));
CREATE INDEX IF NOT EXISTS run_items_status ON run_items(run_id, status);
CREATE TABLE IF NOT EXISTS run_decisions (
  id TEXT PRIMARY KEY, run_id TEXT NOT NULL, kind TEXT NOT NULL, question TEXT NOT NULL,
  options TEXT NOT NULL, answer TEXT, created_at TEXT NOT NULL, answered_at TEXT);
CREATE TABLE IF NOT EXISTS dataset_versions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, version INTEGER NOT NULL,
  format TEXT NOT NULL, path TEXT NOT NULL, counts TEXT NOT NULL, created_at TEXT NOT NULL,
  UNIQUE (run_id, version));
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RunStore:
    def __init__(self, database: Path, files: Path):
        self.database = Path(database)
        self.files = Path(files)
        self._lock = threading.RLock()
        self._connection: sqlite3.Connection | None = None

    @property
    def _conn(self) -> sqlite3.Connection:
        """Open on first use, so importing the app (e.g. during the image build) writes nothing."""
        with self._lock:
            if self._connection is None:
                self.database.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(self.database, check_same_thread=False, isolation_level=None)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.executescript(SCHEMA)
                self._connection = conn
            return self._connection

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def _exec(self, sql: str, params=()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    def _all(self, sql: str, params=()) -> list[dict]:
        with self._lock:
            return [dict(row) for row in self._conn.execute(sql, params).fetchall()]

    def _one(self, sql: str, params=()) -> dict | None:
        rows = self._all(sql, params)
        return rows[0] if rows else None

    # ── Runs ────────────────────────────────────────────────────────────────
    def create_run(self, spec: dict, config: dict) -> str:
        run_id = uuid4().hex[:12]
        stamp = now()
        self._exec("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?)",
                   (run_id, spec.get("requirement_id"), spec["name"], "queued", json.dumps(spec, ensure_ascii=False),
                    json.dumps(config), "{}", None, stamp, stamp))
        return run_id

    def run(self, run_id: str) -> dict | None:
        row = self._one("SELECT * FROM runs WHERE id=?", (run_id,))
        if row:
            for key in ("spec", "config", "state"):
                row[key] = json.loads(row[key])
        return row

    def runs(self) -> list[dict]:
        return self._all("SELECT id, requirement_id, name, status, error, created_at, updated_at "
                         "FROM runs ORDER BY created_at DESC")

    def set_status(self, run_id: str, status: str, error: str | None = None) -> None:
        self._exec("UPDATE runs SET status=?, error=?, updated_at=? WHERE id=?", (status, error, now(), run_id))

    def save_state(self, run_id: str, state: dict) -> None:
        self._exec("UPDATE runs SET state=?, updated_at=? WHERE id=?",
                   (json.dumps(state, ensure_ascii=False), now(), run_id))

    # ── Events ──────────────────────────────────────────────────────────────
    def add_event(self, run_id: str, kind: str, message: str, data: dict | None = None) -> dict:
        stamp = now()
        cursor = self._exec("INSERT INTO run_events (run_id, ts, kind, message, data) VALUES (?,?,?,?,?)",
                            (run_id, stamp, kind, message, json.dumps(data or {}, ensure_ascii=False, default=str)))
        return {"id": cursor.lastrowid, "ts": stamp, "kind": kind, "message": message, "data": data or {}}

    def events(self, run_id: str, after: int = 0, limit: int = 500) -> list[dict]:
        rows = self._all("SELECT * FROM run_events WHERE run_id=? AND id>? ORDER BY id LIMIT ?", (run_id, after, limit))
        for row in rows:
            row["data"] = json.loads(row["data"])
        return rows

    # ── Sources ─────────────────────────────────────────────────────────────
    def save_sources(self, run_id: str, candidates: list, offset: int = 0) -> None:
        with self._lock:
            for rank, item in enumerate(candidates, start=offset):
                self._conn.execute(
                    "INSERT INTO run_sources (run_id, key, rank, status, card, candidate) VALUES (?,?,?,?,?,?) "
                    "ON CONFLICT(run_id, key) DO UPDATE SET card=excluded.card, candidate=excluded.candidate",
                    (run_id, item.key, rank, item.status, json.dumps(item.card(), ensure_ascii=False),
                     item.model_dump_json()))

    def sources(self, run_id: str) -> list[dict]:
        rows = self._all("SELECT * FROM run_sources WHERE run_id=? ORDER BY rank", (run_id,))
        for row in rows:
            row["card"] = json.loads(row["card"])
            row["cursor"] = json.loads(row["cursor"]) if row["cursor"] else None
        return rows

    def update_source(self, run_id: str, key: str, **fields) -> None:
        if "cursor" in fields:
            fields["cursor"] = json.dumps(fields["cursor"]) if fields["cursor"] is not None else None
        assignments = ", ".join(f"{name}=?" for name in fields)
        self._exec(f"UPDATE run_sources SET {assignments} WHERE run_id=? AND key=?", (*fields.values(), run_id, key))

    def bump_source(self, run_id: str, key: str, fetched: int, accepted: int, rejected: int) -> None:
        self._exec("UPDATE run_sources SET fetched=fetched+?, accepted=accepted+?, rejected=rejected+? "
                   "WHERE run_id=? AND key=?", (fetched, accepted, rejected, run_id, key))

    # ── Items ───────────────────────────────────────────────────────────────
    def image_path(self, run_id: str, sha: str) -> Path:
        return self.files / run_id / "images" / sha[:2] / f"{sha}.jpg"

    def has_sha(self, run_id: str, sha: str) -> bool:
        return self._one("SELECT 1 AS hit FROM run_items WHERE run_id=? AND sha=?", (run_id, sha)) is not None

    def refs(self, run_id: str, source_key: str) -> set[str]:
        return {row["ref"] for row in self._all("SELECT ref FROM run_items WHERE run_id=? AND source_key=?",
                                                (run_id, source_key))}

    def phashes(self, run_id: str) -> list[int]:
        return [row["phash"] for row in self._all(
            "SELECT phash FROM run_items WHERE run_id=? AND phash IS NOT NULL AND status!='rejected' ORDER BY id",
            (run_id,))]

    def add_item(self, run_id: str, *, data: bytes | None, source_key: str, ref: str, status: str,
                 label_method: str, boxes: list | None = None, class_label: str | None = None,
                 classes: list[str] | None = None, reason: str = "", disagreement: float | None = None,
                 phash: int | None = None, width: int | None = None, height: int | None = None,
                 license: str = "", origin_url: str = "", detail: dict | None = None, sha: str | None = None) -> int | None:
        sha = sha or hashlib.sha256(data or ref.encode()).hexdigest()
        path = None
        if data is not None and status != "rejected":
            target = self.image_path(run_id, sha)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                staged = target.with_suffix(".part")
                staged.write_bytes(data)
                staged.replace(target)
            path = str(target.relative_to(self.files))
        cursor = self._exec(
            "INSERT OR IGNORE INTO run_items (run_id, sha, source_key, ref, path, width, height, boxes, class_label, "
            "classes, label_method, status, reason, disagreement, phash, license, origin_url, detail, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, sha, source_key, ref, path, width, height, json.dumps(boxes or []), class_label,
             json.dumps(classes or []), label_method, status, reason, disagreement, phash, license, origin_url,
             json.dumps(detail or {}, ensure_ascii=False, default=str), now()))
        return cursor.lastrowid if cursor.rowcount else None

    def items(self, run_id: str, status: str | None = None, order: str = "id", limit: int = 100,
              offset: int = 0) -> list[dict]:
        orders = {"id": "id", "disagreement": "disagreement DESC, id", "random": "sha"}
        where, params = "run_id=?", [run_id]
        if status:
            where += " AND status=?"
            params.append(status)
        rows = self._all(f"SELECT * FROM run_items WHERE {where} ORDER BY {orders.get(order, 'id')} LIMIT ? OFFSET ?",
                         (*params, limit, offset))
        for row in rows:
            for key in ("boxes", "classes", "detail"):
                row[key] = json.loads(row[key])
        return rows

    def item(self, run_id: str, item_id: int) -> dict | None:
        rows = self._all("SELECT * FROM run_items WHERE run_id=? AND id=?", (run_id, item_id))
        for row in rows:
            for key in ("boxes", "classes", "detail"):
                row[key] = json.loads(row[key])
        return rows[0] if rows else None

    def review_item(self, run_id: str, item_id: int, status: str, boxes: list | None = None,
                    class_label: str | None = None, classes: list[str] | None = None) -> None:
        fields = {"status": status, "reviewed_at": now(), "label_method": "manual"}
        if boxes is not None:
            fields["boxes"] = json.dumps(boxes)
        if class_label is not None:
            fields["class_label"] = class_label
        if classes is not None:
            fields["classes"] = json.dumps(classes)
        assignments = ", ".join(f"{name}=?" for name in fields)
        self._exec(f"UPDATE run_items SET {assignments} WHERE run_id=? AND id=?", (*fields.values(), run_id, item_id))

    def counts(self, run_id: str) -> dict:
        totals = {row["status"]: row["n"] for row in self._all(
            "SELECT status, COUNT(*) AS n FROM run_items WHERE run_id=? GROUP BY status", (run_id,))}
        per_class: dict[str, dict[str, int]] = {}
        per_source: dict[str, int] = {}
        for row in self._all("SELECT classes, status, source_key FROM run_items WHERE run_id=? AND status IN "
                             "('accepted','review')", (run_id,)):
            for name in json.loads(row["classes"]):
                per_class.setdefault(name, {"accepted": 0, "review": 0})[row["status"]] += 1
            if row["status"] == "accepted":
                per_source[row["source_key"]] = per_source.get(row["source_key"], 0) + 1
        return {"status": totals, "per_class": per_class, "per_source": per_source}

    # ── Decisions (questions the agent asks the user) ───────────────────────
    def ask(self, run_id: str, kind: str, question: str, options: list[dict]) -> str:
        decision_id = uuid4().hex[:10]
        self._exec("INSERT INTO run_decisions VALUES (?,?,?,?,?,?,?,?)",
                   (decision_id, run_id, kind, question, json.dumps(options, ensure_ascii=False), None, now(), None))
        return decision_id

    def decisions(self, run_id: str, open_only: bool = False) -> list[dict]:
        sql = "SELECT * FROM run_decisions WHERE run_id=?" + (" AND answer IS NULL" if open_only else "")
        rows = self._all(sql + " ORDER BY created_at", (run_id,))
        for row in rows:
            row["options"] = json.loads(row["options"])
        return rows

    def answer(self, run_id: str, decision_id: str, answer: str) -> bool:
        cursor = self._exec("UPDATE run_decisions SET answer=?, answered_at=? WHERE run_id=? AND id=? AND answer IS NULL",
                            (answer, now(), run_id, decision_id))
        return cursor.rowcount > 0

    # ── Versions ────────────────────────────────────────────────────────────
    def add_version(self, run_id: str, fmt: str, path: str, counts: dict) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(MAX(version), 0) + 1 FROM dataset_versions WHERE run_id=?",
                                     (run_id,)).fetchone()
            version = int(row[0])
            self._conn.execute("INSERT INTO dataset_versions (run_id, version, format, path, counts, created_at) "
                               "VALUES (?,?,?,?,?,?)", (run_id, version, fmt, path, json.dumps(counts), now()))
        return version

    def next_version(self, run_id: str) -> int:
        row = self._one("SELECT COALESCE(MAX(version), 0) + 1 AS v FROM dataset_versions WHERE run_id=?", (run_id,))
        return int(row["v"])

    def versions(self, run_id: str) -> list[dict]:
        rows = self._all("SELECT * FROM dataset_versions WHERE run_id=? ORDER BY version", (run_id,))
        for row in rows:
            row["counts"] = json.loads(row["counts"])
        return rows
