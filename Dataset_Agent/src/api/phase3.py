"""Start source searches and restore their progress for a confirmed dataset."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from collections.abc import Callable
from uuid import UUID

from fastapi import APIRouter, HTTPException

from src.api.phase2 import read_saved_plan
from src.models.plan import DatasetPlan
from src.agents.dataset_planner import validate_plan
from src.models.requirements import DatasetRequirement
from src.services.source_search import SourceSearchJobs, plan_fingerprint
from src.tools.dataset_search import source_entries


def discovery_routes(database: Path, load_requirement: Callable, jobs: SourceSearchJobs) -> APIRouter:
    router = APIRouter(prefix="/api/phase3/requirements/{requirement_id}/discovery")

    @router.get("")
    def read_discovery(requirement_id: UUID):
        load_requirement(requirement_id)
        saved = read_saved_plan(database, requirement_id)
        plan = saved["plan"] if saved else None
        discovery = jobs.read(str(requirement_id))
        if discovery:
            discovery["stale"] = not plan or discovery["plan_hash"] != plan_fingerprint(plan)
        return {"saved_plan": saved, "sources": source_entries(plan) if plan else [], "discovery": discovery}

    @router.get("/history")
    def history(requirement_id: UUID):
        load_requirement(requirement_id)
        with closing(sqlite3.connect(database)) as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='search_history'").fetchone():
                return []
            return [json.loads(row[0]) for row in conn.execute(
                "SELECT payload FROM search_history WHERE rid=? ORDER BY rowid DESC", (str(requirement_id),))]

    @router.post("", status_code=202)
    async def start_discovery(requirement_id: UUID):
        record = load_requirement(requirement_id)
        saved = read_saved_plan(database, requirement_id)
        if not saved:
            raise HTTPException(409, "Xác nhận và lưu kế hoạch trước khi tìm nguồn.")
        plan = DatasetPlan.model_validate(saved["plan"])
        validate_plan(plan, DatasetRequirement.model_validate(record["requirement"]))
        if not any(entry["mode"] == "automatic" for entry in source_entries(saved["plan"])):
            raise HTTPException(409, "Các nguồn này hỗ trợ tra cứu trên trang nguồn. Chọn truy vấn để tiếp tục.")
        job = await jobs.start(str(requirement_id), saved["plan"])
        return {"discovery": job}

    return router

