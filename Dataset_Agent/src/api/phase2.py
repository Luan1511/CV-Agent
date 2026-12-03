"""Dataset acquisition plans for confirmed requirements."""
import asyncio
import json
import logging
import sqlite3
from collections.abc import Callable
from datetime import datetime, timezone
from contextlib import closing
from pathlib import Path
from uuid import UUID

import httpx
from fastapi import APIRouter, HTTPException

from src.agents.dataset_planner import plan_dataset, validate_plan
from src.models.plan import DatasetPlan
from src.models.requirements import DatasetRequirement
from src.services.llm.nvidia_provider import NVIDIAConfigurationError

logger = logging.getLogger(__name__)


def read_saved_plan(database: Path, requirement_id: UUID) -> dict | None:
    with closing(sqlite3.connect(database)) as conn:
        exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='dataset_plans'").fetchone()
        row = conn.execute("SELECT payload FROM dataset_plans WHERE requirement_id=?", (str(requirement_id),)).fetchone() if exists else None
    return json.loads(row[0]) if row else None


def plan_routes(database: Path, load_requirement: Callable[[UUID], dict]) -> APIRouter:
    router = APIRouter(prefix="/api/phase2/requirements/{requirement_id}/plan")

    @router.get("")
    def read_plan(requirement_id: UUID):
        load_requirement(requirement_id)
        return {"saved": read_saved_plan(database, requirement_id)}

    @router.post("/draft")
    async def draft_plan(requirement_id: UUID):
        record = await asyncio.to_thread(load_requirement, requirement_id)
        requirement = DatasetRequirement.model_validate(record["requirement"])
        try:
            result = await asyncio.wait_for(
                plan_dataset({"requirement": requirement, "user_request": record["user_request"]}),
                timeout=90,
            )
        except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
            raise HTTPException(504, "NVIDIA NIM phản hồi quá lâu. Hãy thử lại.") from exc
        except NVIDIAConfigurationError as exc:
            raise HTTPException(503, "Thiếu NVIDIA_API_KEY trong .env.") from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 429:
                raise HTTPException(429, "NVIDIA NIM đang giới hạn lượt gọi. Hãy thử lại sau.") from exc
            if exc.response.status_code in (401, 403):
                raise HTTPException(502, "NVIDIA NIM từ chối truy cập. Kiểm tra API key và quyền dùng model.") from exc
            logger.warning("Planning upstream HTTP %s", exc.response.status_code)
            raise HTTPException(502, "NVIDIA NIM chưa xử lý được kế hoạch. Hãy thử lại.") from exc
        except Exception as exc:
            logger.warning("Planning failed (%s)", type(exc).__name__)
            raise HTTPException(502, "Chưa tạo được kế hoạch hợp lệ. Hãy thử lại.") from exc
        return {"plan": result["plan"].model_dump(mode="json")}

    @router.put("")
    def save_plan(requirement_id: UUID, plan: DatasetPlan):
        record = load_requirement(requirement_id)
        requirement = DatasetRequirement.model_validate(record["requirement"])
        try:
            validate_plan(plan, requirement)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        saved = {
            "requirement_id": str(requirement_id),
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "plan": plan.model_dump(mode="json"),
        }
        with closing(sqlite3.connect(database)) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS dataset_plans (requirement_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            conn.execute(
                "INSERT INTO dataset_plans VALUES (?, ?) ON CONFLICT(requirement_id) DO UPDATE SET payload=excluded.payload",
                (str(requirement_id), json.dumps(saved, ensure_ascii=False)),
            )
        return {"saved": saved}

    return router
