"""Persisted source-search jobs for the local, single-worker preview server."""
import asyncio
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
import logging
from pathlib import Path
import sqlite3
from uuid import uuid4

import httpx

from src.tools.dataset_search import search_datasets, source_entries

logger = logging.getLogger(__name__)


def plan_fingerprint(plan: dict) -> str:
    return sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SourceSearchJobs:
    def __init__(self, database: Path):
        self.database = database
        self.tasks: dict[str, asyncio.Task] = {}
        self.lock = asyncio.Lock()

    def read(self, requirement_id: str) -> dict | None:
        if not self.database.exists():
            return None
        with closing(sqlite3.connect(self.database)) as conn:
            exists = conn.execute("SELECT 1 FROM sqlite_master WHERE name='source_searches' AND type='table'").fetchone()
            row = conn.execute("SELECT payload FROM source_searches WHERE requirement_id=?", (requirement_id,)).fetchone() if exists else None
        return json.loads(row[0]) if row else None

    def save(self, job: dict) -> None:
        job["updated_at"] = now()
        with closing(sqlite3.connect(self.database)) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS source_searches (requirement_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            conn.execute(
                "INSERT INTO source_searches VALUES (?, ?) ON CONFLICT(requirement_id) DO UPDATE SET payload=excluded.payload",
                (job["requirement_id"], json.dumps(job, ensure_ascii=False)),
            )

    def recover(self) -> None:
        if not self.database.exists():
            return
        with closing(sqlite3.connect(self.database)) as conn:
            exists = conn.execute("SELECT 1 FROM sqlite_master WHERE name='source_searches' AND type='table'").fetchone()
            rows = conn.execute("SELECT payload FROM source_searches").fetchall() if exists else []
        for row in rows:
            job = json.loads(row[0])
            if job["status"] == "running":
                job["status"] = "interrupted"
                self.save(job)

    async def start(self, requirement_id: str, plan: dict) -> dict:
        fingerprint = plan_fingerprint(plan)
        async with self.lock:
            existing = self.read(requirement_id)
            if existing and existing["status"] == "running" and existing["plan_hash"] == fingerprint:
                return existing
            previous = self.tasks.get(requirement_id)
            if previous:
                previous.cancel()
                await asyncio.gather(previous, return_exceptions=True)
            if existing:
                with closing(sqlite3.connect(self.database)) as conn, conn:
                    conn.execute("CREATE TABLE IF NOT EXISTS search_history (id TEXT PRIMARY KEY, rid TEXT, payload TEXT)")
                    conn.execute("INSERT OR IGNORE INTO search_history VALUES (?,?,?)",
                                 (existing["id"], requirement_id, json.dumps(existing, ensure_ascii=False)))
            entries = source_entries(plan)
            job = {
                "id": str(uuid4()), "requirement_id": requirement_id, "plan_hash": fingerprint,
                "status": "running", "started_at": now(), "updated_at": now(),
                "completed_queries": 0,
                "total_queries": sum(len(entry["queries"]) for entry in entries if entry["mode"] == "automatic"),
                "sources": entries,
            }
            self.save(job)
            self.tasks[requirement_id] = asyncio.create_task(self.run(job))
            return job

    async def run(self, job: dict) -> None:
        try:
            successful_queries = 0
            failed_queries = 0
            async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
                for source in job["sources"]:
                    if source["mode"] == "manual":
                        continue
                    source["status"] = "searching"
                    self.save(job)
                    seen = set()
                    for query in source["queries"]:
                        try:
                            results = await search_datasets(client, source["source"], query)
                            for result in results:
                                if result.dataset_id not in seen:
                                    seen.add(result.dataset_id)
                                    source["results"].append(result.model_dump(mode="json"))
                            successful_queries += 1
                        except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
                            failed_queries += 1
                            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                            message = {
                                401: "Nguồn yêu cầu đăng nhập để tìm kiếm.",
                                403: "Nguồn từ chối kết nối. Bạn có thể mở trang nguồn bên dưới.",
                                429: "Nguồn đang giới hạn lượt tìm kiếm. Hãy thử lại sau.",
                            }.get(status, "Truy vấn chưa hoàn tất. Kiểm tra kết nối hoặc mở trang nguồn.")
                            source["errors"].append({"query": query, "message": message})
                            logger.warning("Dataset search failed for %s (%s)", source["source"], type(exc).__name__)
                        source["completed_queries"] += 1
                        job["completed_queries"] += 1
                        self.save(job)
                    if len(source["errors"]) == len(source["queries"]):
                        source["status"] = "failed"
                    else:
                        source["status"] = "partial" if source["errors"] else "completed"
                    self.save(job)
            job["status"] = "completed"
            if failed_queries:
                job["status"] = "partial" if successful_queries else "failed"
        except asyncio.CancelledError:
            job["status"] = "interrupted"
            raise
        except Exception:
            job["status"] = "failed"
            logger.exception("Source search stopped unexpectedly")
        finally:
            try:
                self.save(job)
            finally:
                self.tasks.pop(job["requirement_id"], None)

    async def close(self) -> None:
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

