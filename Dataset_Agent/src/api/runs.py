"""HTTP API of the collection agent: start/pause/stop runs, live events (SSE), review, versions."""
from __future__ import annotations

import asyncio
import json
import time
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from src.agent.coverage import coverage
from src.agent.runner import RunManager
from src.agent.spec import DatasetSpec, RunConfig

FINAL = ("completed", "stopped", "failed")


class StartRun(BaseModel):
    requirement_id: str
    config: RunConfig = Field(default_factory=RunConfig)


class ReviewAction(BaseModel):
    action: Literal["accept", "reject"]
    boxes: list[dict] | None = None
    class_label: str | None = None


class DecisionAnswer(BaseModel):
    answer: str = Field(min_length=1, max_length=40)


def live_elapsed(run: dict) -> float:
    state = run["state"]
    if run["status"] in ("running", "waiting", "queued") and state.get("running_since"):
        return float(state.get("elapsed_before", 0)) + max(0.0, time.time() - float(state["running_since"]))
    return float(state.get("elapsed", 0))


def run_routes(manager: RunManager, get_requirement) -> APIRouter:
    router = APIRouter(prefix="/api/runs")
    store = manager.store

    def load(run_id: str) -> dict:
        run = store.run(run_id)
        if run is None:
            raise HTTPException(404, "Không tìm thấy lượt chạy.")
        return run

    def view(run: dict) -> dict:
        spec, config = DatasetSpec(**run["spec"]), RunConfig(**run["config"])
        sources = store.sources(run["id"])
        return {
            "id": run["id"], "name": run["name"], "status": run["status"], "error": run["error"],
            "requirement_id": run["requirement_id"], "created_at": run["created_at"], "updated_at": run["updated_at"],
            "spec": run["spec"], "config": run["config"],
            "coverage": coverage(spec, store.counts(run["id"]), config),
            "sources": [{**row["card"], "status": row["status"], "fetched": row["fetched"],
                         "accepted": row["accepted"], "rejected": row["rejected"], "note": row["note"]}
                        for row in sources],
            "decisions": store.decisions(run["id"], open_only=True),
            "versions": store.versions(run["id"]),
            "elapsed": live_elapsed(run), "downloads": run["state"].get("downloads", 0),
            "replans": run["state"].get("replans", 0),
        }

    @router.post("", status_code=201)
    async def start(payload: StartRun):
        record = get_requirement(payload.requirement_id)
        run_id = manager.create(record, payload.config)
        return view(load(run_id))

    @router.get("")
    def list_runs(requirement_id: str | None = None):
        rows = store.runs()
        return [row for row in rows if requirement_id is None or row["requirement_id"] == requirement_id]

    @router.get("/versions")
    def all_versions():
        """Every exported dataset version, newest first (the Lab picks training data from here)."""
        result = []
        for row in store.runs():
            run = store.run(row["id"])
            for version in store.versions(row["id"]):
                result.append({"run_id": row["id"], "run_name": row["name"], "version": version["version"],
                               "format": version["format"], "created_at": version["created_at"],
                               "classes": run["spec"]["classes"], "task_type": run["spec"]["task_type"],
                               "counts": version["counts"]})
        return sorted(result, key=lambda item: (item["created_at"], item["version"]), reverse=True)

    @router.get("/{run_id}")
    def get_run(run_id: str):
        return view(load(run_id))

    @router.post("/{run_id}/pause")
    def pause(run_id: str):
        run = load(run_id)
        if run["status"] not in ("running", "waiting", "queued"):
            raise HTTPException(409, "Lượt chạy không ở trạng thái chạy.")
        manager.pause(run_id)
        return {"status": "pausing"}

    @router.post("/{run_id}/resume")
    def resume(run_id: str):
        run = load(run_id)
        if run["status"] not in ("paused", "failed", "stopped", "completed"):
            raise HTTPException(409, "Lượt chạy đang chạy.")
        manager.start(run_id)
        return {"status": "resuming"}

    @router.post("/{run_id}/stop")
    def stop(run_id: str):
        load(run_id)
        manager.stop(run_id)
        return {"status": "stopping"}

    @router.get("/{run_id}/events")
    def events(run_id: str, after: int = 0, limit: int = Query(500, le=2000)):
        load(run_id)
        return store.events(run_id, after, limit)

    @router.get("/{run_id}/stream")
    async def stream(run_id: str, request: Request, after: int = 0):
        load(run_id)
        queue = manager.subscribe(run_id)

        async def body():
            last = after
            try:
                for event in store.events(run_id, after, 2000):
                    last = event["id"]
                    yield f"id: {event['id']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
                while not await request.is_disconnected():
                    try:
                        event = await asyncio.wait_for(queue.get(), 15)
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    if event["id"] <= last:
                        continue
                    last = event["id"]
                    yield f"id: {event['id']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
            finally:
                manager.unsubscribe(run_id, queue)

        return StreamingResponse(body(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @router.get("/{run_id}/items")
    def items(run_id: str, status: str | None = None, order: Literal["id", "disagreement", "random"] = "id",
              limit: int = Query(60, le=500), offset: int = 0):
        load(run_id)
        return store.items(run_id, status, order, limit, offset)

    @router.get("/{run_id}/items/{item_id}/image")
    def image(run_id: str, item_id: int):
        item = store.item(run_id, item_id)
        if item is None or not item["path"]:
            raise HTTPException(404, "Không có ảnh.")
        return FileResponse(store.files / item["path"], media_type="image/jpeg")

    @router.post("/{run_id}/items/{item_id}")
    def review(run_id: str, item_id: int, payload: ReviewAction):
        run = load(run_id)
        item = store.item(run_id, item_id)
        if item is None:
            raise HTTPException(404, "Không tìm thấy ảnh.")
        if payload.action == "reject":
            store.review_item(run_id, item_id, "rejected")
        else:
            classes = set(run["spec"]["classes"])
            boxes = payload.boxes if payload.boxes is not None else item["boxes"]
            if any(box.get("label") not in classes for box in boxes):
                raise HTTPException(422, "Box có nhãn ngoài danh sách lớp.")
            label = payload.class_label or item["class_label"]
            names = sorted({box["label"] for box in boxes}) or ([label] if label else [])
            if not names:
                raise HTTPException(422, "Ảnh được nhận cần ít nhất một box hoặc nhãn lớp.")
            store.review_item(run_id, item_id, "accepted", boxes=boxes, class_label=label, classes=names)
        return store.item(run_id, item_id)

    @router.post("/{run_id}/decisions/{decision_id}")
    async def decide(run_id: str, decision_id: str, payload: DecisionAnswer):
        load(run_id)
        if not store.answer(run_id, decision_id, payload.answer):
            raise HTTPException(409, "Câu hỏi đã được trả lời hoặc không tồn tại.")
        return {"status": "answered"}

    @router.post("/{run_id}/versions", status_code=201)
    async def new_version(run_id: str):
        run = load(run_id)
        if run["status"] not in FINAL + ("paused",):
            raise HTTPException(409, "Hãy tạm dừng hoặc chờ lượt chạy kết thúc trước khi xuất phiên bản.")
        from src.agent.export import export_version

        spec, config = DatasetSpec(**run["spec"]), RunConfig(**run["config"])
        if not store.counts(run_id)["status"].get("accepted"):
            raise HTTPException(409, "Chưa có ảnh nào được nhận.")
        version, path, summary = await asyncio.to_thread(export_version, store, run_id, spec, config.output_format)
        await manager.emit(run_id, "version.created", f"Đã xuất phiên bản v{version}.", {"version": version, "summary": summary})
        return {"version": version, "path": path, "summary": summary}

    @router.get("/{run_id}/versions/{version}/download")
    def download(run_id: str, version: int):
        load(run_id)
        row = next((item for item in store.versions(run_id) if item["version"] == version), None)
        if row is None:
            raise HTTPException(404, "Không có phiên bản này.")
        archive = (store.files / row["path"]).with_suffix(".zip")
        if not archive.is_file():
            raise HTTPException(404, "Tệp nén không còn.")
        return FileResponse(archive, filename=f"{run_id}-v{version}.zip", media_type="application/zip")

    return router
