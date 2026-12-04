"""Local API and existing Dataset Agent interface for Phase 1."""
from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from datetime import datetime, timezone
from contextlib import asynccontextmanager, closing
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
import httpx
from pydantic import BaseModel, Field, field_validator, model_validator

from src.agents.requirement_analyzer import analyze_requirements
from src.api.phase2 import plan_routes
from src.api.samples import sample_routes
from src.api.phase3 import discovery_routes
from src.api.lab import lab_routes, recover_lab
from src.api.runs import run_routes
from src.agent.runner import RunManager
from src.agent.store import RunStore
from src.services.source_search import SourceSearchJobs
from src.models.requirements import DatasetRequirement, SearchMode, TaskType
from src.services.llm.nvidia_provider import NVIDIAConfigurationError

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)
ANNOTATIONS = {
    "object_detection": "bbox",
    "classification": "class_label",
    "segmentation": "polygon",
    "keypoint": "keypoint",
}
FORMATS = {
    "object_detection": {"COCO", "YOLO"},
    "classification": {"CSV", "ImageFolder"},
    "segmentation": {"COCO", "YOLO"},
    "keypoint": {"COCO", "YOLO"},
}


class AnalyzeRequest(BaseModel):
    user_request: str = Field(min_length=3, max_length=4000)

    search_mode: SearchMode = "auto"

    @field_validator("user_request", mode="before")
    @classmethod
    def strip_request(cls, value):
        return value.strip() if isinstance(value, str) else value


class ConfirmRequest(AnalyzeRequest):
    name: str = Field(min_length=1, max_length=80)
    output_format: Literal["COCO", "YOLO", "CSV", "ImageFolder"]
    requirement: DatasetRequirement

    @field_validator("name", mode="before")
    @classmethod
    def strip_name(cls, value):
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def check_requirement(self):
        req = self.requirement
        classes = list(dict.fromkeys(value.strip() for value in req.classes if value.strip()))
        if not 1 <= len(classes) <= 100 or any(len(name) > 100 for name in classes):
            raise ValueError("Cần từ 1 đến 100 lớp hợp lệ.")
        if req.annotation_type != ANNOTATIONS[req.task_type]:
            raise ValueError("Kiểu nhãn không khớp với bài toán.")
        if self.output_format not in FORMATS[req.task_type]:
            raise ValueError("Định dạng xuất không khớp với bài toán.")
        if req.target_images > 1000000 or len(req.description) > 4000:
            raise ValueError("Mục tiêu ảnh hoặc mô tả vượt giới hạn.")
        if len(req.search_keywords) > 30 or any(len(word) > 150 for word in req.search_keywords):
            raise ValueError("Từ khóa vượt giới hạn.")
        req.classes = classes
        req.search_keywords = list(dict.fromkeys(word.strip() for word in req.search_keywords if word.strip()))
        return self


def create_app(db_path: Path | None = None, run_manager: RunManager | None = None) -> FastAPI:
    database = db_path or ROOT / "data" / "phase1" / "requirements.sqlite3"
    jobs = SourceSearchJobs(database)
    data_root = ROOT / "data" if db_path is None else database.parent
    runs = run_manager or RunManager(RunStore(data_root / "agent" / "runs.sqlite3", data_root / "datasets"), ROOT / "data")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        jobs.recover()
        recover_lab(database)
        runs.recover()
        try:
            yield
        finally:
            await jobs.close()
            await runs.close()

    app = FastAPI(title="Dataset Agent · Requirements, plans and source search", lifespan=lifespan)

    def save(record: dict) -> None:
        database.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(database)) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS requirements (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            conn.execute(
                "INSERT INTO requirements VALUES (?, ?)",
                (record["id"], json.dumps(record, ensure_ascii=False)),
            )

    @app.post("/api/phase1/analyze")
    async def analyze(payload: AnalyzeRequest):
        try:
            result = await asyncio.wait_for(
                analyze_requirements(
                    {"user_request": payload.user_request}, interactive=True, search_mode=payload.search_mode,
                ),
                timeout=45,
            )
        except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
            raise HTTPException(504, "NVIDIA NIM phản hồi quá lâu. Hãy thử lại.") from exc
        except NVIDIAConfigurationError as exc:
            raise HTTPException(503, "Thêm NVIDIA_API_KEY vào .env rồi khởi động lại máy chủ.") from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status in (401, 403):
                raise HTTPException(502, "NVIDIA NIM từ chối truy cập. Kiểm tra NVIDIA_API_KEY và quyền dùng model.") from exc
            if status == 429:
                raise HTTPException(429, "NVIDIA NIM đang giới hạn lượt gọi. Hãy thử lại sau.") from exc
            logger.warning("NVIDIA NIM returned HTTP %s", status)
            raise HTTPException(502, "NVIDIA NIM không xử lý được yêu cầu. Kiểm tra cấu hình model rồi thử lại.") from exc
        except Exception as exc:
            logger.warning("Requirement analysis failed (%s)", type(exc).__name__)
            raise HTTPException(
                502, "Không phân tích được yêu cầu. Kiểm tra cấu hình NVIDIA NIM rồi thử lại."
            ) from exc
        if result.get("clarification_questions"):
            return {"status": "clarification_needed", "questions": result["clarification_questions"]}
        req = result["requirement"]
        return {
            "status": "ready_to_review",
            "requirement": req.model_dump(mode="json"),
            "output_format": "CSV" if req.task_type == TaskType.CLASSIFICATION else "COCO",
        }

    @app.post("/api/phase1/requirements", status_code=201)
    async def confirm(payload: ConfirmRequest):
        record = {
            **payload.model_dump(mode="json"),
            "id": str(uuid4()),
            "status": "confirmed",
            "confirmed_at": datetime.now(timezone.utc).isoformat(),
        }
        await asyncio.to_thread(save, record)
        return record

    @app.get("/api/phase1/requirements")
    def list_requirements():
        if not database.is_file():
            return []
        with closing(sqlite3.connect(database)) as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='requirements'").fetchone():
                return []
            return [{"id": record["id"], "name": record["name"], "confirmed_at": record["confirmed_at"]}
                    for (payload,) in conn.execute("SELECT payload FROM requirements ORDER BY rowid DESC")
                    if (record := json.loads(payload))]

    @app.get("/api/phase1/requirements/{requirement_id}")
    def get_requirement(requirement_id: UUID):
        if not database.is_file():
            raise HTTPException(404, "Không tìm thấy yêu cầu.")
        with closing(sqlite3.connect(database)) as conn, conn:
            row = conn.execute("SELECT payload FROM requirements WHERE id = ?", (str(requirement_id),)).fetchone()
        if row is None:
            raise HTTPException(404, "Không tìm thấy yêu cầu.")
        return json.loads(row[0])

    app.include_router(plan_routes(database, get_requirement))
    app.include_router(sample_routes(database, get_requirement, jobs))
    app.include_router(discovery_routes(database, get_requirement, jobs))

    app.include_router(lab_routes(ROOT / "data", database, runs.store))
    app.include_router(run_routes(runs, get_requirement))
    app.state.runs = runs

    ui = ROOT / "frontend"
    if (ui / "index.html").is_file():
        app.mount("/", StaticFiles(directory=ui, html=True), name="frontend")
    return app


app = create_app()
