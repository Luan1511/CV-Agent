"""Persistent Lab runs with one active GPU job per deployment."""

from contextlib import closing
from importlib.util import find_spec
import json
import logging
from pathlib import Path
import sqlite3
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse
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


class TrainingRequest(BaseModel):
    epochs: int = Field(default=20, ge=1, le=100)
    batch_size: int = Field(default=2, ge=1, le=4)
    learning_rate: float = Field(default=0.0025, ge=0.00001, le=0.05)
    seed: int = Field(default=2017, ge=0, le=2147483647)
    label_source: Literal["grounding_dino", "coco", "agent"] = "grounding_dino"
    teacher_threshold: float = Field(default=0.35, ge=0, le=1)
    agent_run_id: str | None = Field(default=None, max_length=40)
    agent_version: int | None = Field(default=None, ge=1)


def recover_lab(database: Path):
    if not database.is_file():
        return
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.executescript(SCHEMA)
        conn.execute("UPDATE lab_runs SET status = 'interrupted' WHERE status = 'running'")


def decode_run(row):
    return {**json.loads(row[1]), "status": row[0]}


def lab_routes(data_dir: Path, database: Path, agent_store=None):
    router = APIRouter(prefix="/api/lab")

    def agent_version_dir(request: "TrainingRequest") -> str:
        if agent_store is None or not request.agent_run_id or not request.agent_version:
            raise HTTPException(422, "Chọn một phiên bản dataset do agent tạo.")
        run = agent_store.run(request.agent_run_id)
        version = next((item for item in agent_store.versions(request.agent_run_id)
                        if item["version"] == request.agent_version), None) if run else None
        if version is None:
            raise HTTPException(404, "Không tìm thấy phiên bản dataset.")
        if run["spec"]["task_type"] != "object_detection" or version["format"] not in ("COCO", "YOLO"):
            raise HTTPException(422, "Lab cần dataset phát hiện đối tượng ở định dạng COCO hoặc YOLO.")
        from src.core.terms import match_label, resolve_terms
        if not any(match_label(name, resolve_terms({"classes": ["motorcycle"]})) for name in run["spec"]["classes"]):
            raise HTTPException(422, "Tập test của Lab là xe máy (COCO); dataset cần có lớp xe máy.")
        return str(agent_store.files / version["path"])

    def reference_ready(*packages):
        reference = coco_reference(data_dir)
        if not reference:
            raise HTTPException(409, "Chưa tải đủ ảnh và nhãn COCO trên máy chủ.")
        if any(find_spec(package) is None for package in ("torch", "transformers", "torchvision", "scipy", *packages)):
            raise HTTPException(503, "Máy chủ chưa cài thư viện chạy model Lab.")
        return reference

    def create_run(**fields):
        run = {"id": str(uuid4()), "status": "running", "stage": "queued", **fields}
        database.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(database)) as conn, conn:
            conn.executescript(SCHEMA)
            try:
                conn.execute("INSERT INTO lab_runs VALUES (?, ?, ?)",
                             (run["id"], run["status"], json.dumps(run)))
            except sqlite3.IntegrityError:
                raise HTTPException(409, "Lab đang có một lượt chạy. Hãy đợi lượt đó hoàn tất.")
        return run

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

    def train(run):
        def progress(**fields):
            run.update(fields)
            save(run)

        try:
            import torch
            from src.services.lab_training import train_lab_model

            if not torch.cuda.is_available():
                run.update(status="failed", error="Container Lab chưa truy cập được GPU NVIDIA.")
            else:
                output = data_dir / "lab" / "training" / run["id"]
                run["results"] = train_lab_model(data_dir, output, run["config"], progress)
                run["status"] = "completed"
        except Exception:
            logger.exception("Lab training failed [%s]", run["id"])
            run.update(status="failed", error="Huấn luyện thất bại. Xem log của web rồi thử lại.")
        save(run)

    @router.get("/references")
    def references():
        reference = coco_reference(data_dir)
        return {"references": [reference] if reference else []}

    @router.post("/runs", status_code=202)
    def start(request: RunRequest, tasks: BackgroundTasks):
        reference = reference_ready()
        thresholds = [request.owlv2, request.grounding_dino]
        run = create_run(model=None, completed=0, total=2 * reference["images"], thresholds=thresholds)
        tasks.add_task(execute, run.copy(), thresholds)
        return run

    @router.post("/training-runs", status_code=202)
    def start_training(request: TrainingRequest, tasks: BackgroundTasks):
        config = request.model_dump()
        if request.label_source == "agent":
            config["agent_dataset_dir"] = agent_version_dir(request)
        reference_ready("pycocotools")
        run = create_run(kind="training", config=config, history=[],
                         epoch=0, completed=0, total=0)
        tasks.add_task(train, run.copy())
        return run

    @router.get("/training-runs")
    def training_history():
        if not database.is_file():
            return {"runs": []}
        with closing(sqlite3.connect(database)) as conn:
            conn.executescript(SCHEMA)
            rows = conn.execute("""SELECT status, payload FROM lab_runs
                WHERE json_extract(payload, '$.kind') = 'training' ORDER BY rowid DESC LIMIT 30""").fetchall()
        return {"runs": [decode_run(row) for row in rows]}

    @router.get("/runs/{run_id}")
    def status(run_id: UUID):
        if database.is_file():
            with closing(sqlite3.connect(database)) as conn:
                conn.executescript(SCHEMA)
                row = conn.execute("SELECT status, payload FROM lab_runs WHERE id=?", (str(run_id),)).fetchone()
            if row:
                return decode_run(row)
        raise HTTPException(404, "Không tìm thấy lượt chạy Lab.")

    @router.get("/training-runs/{run_id}/checkpoint")
    def checkpoint(run_id: UUID):
        run = status(run_id)
        file = data_dir / "lab" / "training" / str(run_id) / "best.pt"
        if run.get("kind") != "training" or run["status"] != "completed" or not file.is_file():
            raise HTTPException(404, "Chưa có checkpoint huấn luyện.")
        return FileResponse(file, filename=f"fasterrcnn-{run_id}.pt", media_type="application/octet-stream")

    return router
