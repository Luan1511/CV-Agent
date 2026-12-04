"""Persistent Lab runs with one active benchmark per deployment."""

from contextlib import closing
from importlib.util import find_spec
import json
import logging
from pathlib import Path
import sqlite3
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field

from src.services.lab_detection import benchmark
from src.storage.lab_reference import coco_reference

logger = logging.getLogger(__name__)
SCHEMA = """
CREATE TABLE IF NOT EXISTS lab_runs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS lab_one_active ON lab_runs(status) WHERE status = 'running';
"""


class RunRequest(BaseModel):
    owlv2: float = Field(ge=0, le=1)
    grounding_dino: float = Field(ge=0, le=1)


def recover_lab(database: Path):
    if not database.is_file():
        return
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.executescript(SCHEMA)
        conn.execute("UPDATE lab_runs SET status = 'interrupted' WHERE status = 'running'")


def lab_routes(data_dir: Path, database: Path):
    router = APIRouter(prefix="/api/lab")

    def save(run):
        with closing(sqlite3.connect(database)) as conn, conn:
            conn.execute("UPDATE lab_runs SET status=?, payload=? WHERE id=?",
                         (run["status"], json.dumps(run), run["id"]))

    def execute(run, thresholds):
        def progress(completed, model, stage):
            run.update(completed=completed, model=model, stage=stage)
            if stage == "loading" or completed % 5 == 0 or completed == run["total"]:
                save(run)

        try:
            run["results"] = benchmark(data_dir, thresholds, progress)
            run["status"] = "completed"
        except Exception:
            logger.exception("Lab benchmark failed [%s]", run["id"])
            run.update(status="failed", error="Thí nghiệm thất bại. Xem log của web rồi thử lại.")
        save(run)

    @router.get("/references")
    def references():
        reference = coco_reference(data_dir)
        return {"references": [reference] if reference else []}

    @router.post("/runs", status_code=202)
    def start(request: RunRequest, tasks: BackgroundTasks):
        reference = coco_reference(data_dir)
        if not reference:
            raise HTTPException(409, "Chưa tải đủ ảnh và nhãn COCO trên máy chủ.")
        if any(find_spec(package) is None for package in ("torch", "transformers", "torchvision", "scipy")):
            raise HTTPException(503, "Máy chủ chưa cài thư viện chạy model Lab.")
        thresholds = [request.owlv2, request.grounding_dino]
        run = {"id": str(uuid4()), "status": "running", "stage": "queued", "model": None,
               "completed": 0, "total": 2 * reference["images"], "thresholds": thresholds}
        database.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(database)) as conn, conn:
            conn.executescript(SCHEMA)
            try:
                conn.execute("INSERT INTO lab_runs VALUES (?, ?, ?)",
                             (run["id"], run["status"], json.dumps(run)))
            except sqlite3.IntegrityError:
                raise HTTPException(409, "Một thí nghiệm COCO đang chạy. Hãy thử lại khi lượt đó hoàn tất.")
        tasks.add_task(execute, run.copy(), thresholds)
        return run

    @router.get("/runs/{run_id}")
    def status(run_id: UUID):
        if database.is_file():
            with closing(sqlite3.connect(database)) as conn:
                conn.executescript(SCHEMA)
                row = conn.execute("SELECT status, payload FROM lab_runs WHERE id=?", (str(run_id),)).fetchone()
            if row:
                return {**json.loads(row[1]), "status": row[0]}
        raise HTTPException(404, "Không tìm thấy lượt chạy Lab.")

    return router
