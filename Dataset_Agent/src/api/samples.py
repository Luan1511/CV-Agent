"""Sample evidence, source decisions and per-image review tied to a requirement."""
import asyncio
from contextlib import closing
import json
import sqlite3
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field
import httpx

from src.tools.source_sample import get_sample
from src.api.annotation_audit import evaluate


class Candidate(BaseModel):
    platform: Literal["kaggle", "huggingface"]
    dataset_id: str = Field(min_length=1, max_length=240)


class Decision(BaseModel):
    status: Literal["accepted", "rejected"]
    reason: str = Field(default="", max_length=500)


class Box(BaseModel):
    label: str = Field(min_length=1, max_length=150)
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    w: float = Field(gt=0, le=1)
    h: float = Field(gt=0, le=1)


class Inspection(BaseModel):
    boxes: list[Box] | None = Field(default=None, max_length=500)
    class_label: str | None = Field(default=None, max_length=150)
    status: Literal["verified", "needs_edit", "irrelevant"]
    note: str = Field(default="", max_length=500)


def prepare(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS sampled_sources (
        id TEXT PRIMARY KEY, rid TEXT, platform TEXT, dataset TEXT, run TEXT, info TEXT,
        status TEXT DEFAULT 'sampled', reason TEXT DEFAULT '', UNIQUE(rid, platform, dataset))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS sample_images (
        id TEXT PRIMARY KEY, sid TEXT, file TEXT, boxes TEXT, data BLOB,
        review TEXT DEFAULT 'pending', note TEXT DEFAULT '')""")


    conn.execute("""CREATE TABLE IF NOT EXISTS reviewed_geometry (
        iid TEXT PRIMARY KEY, payload TEXT NOT NULL)""")


def sample_routes(database, load_requirement, jobs):
    router = APIRouter(prefix="/api/requirements/{rid}/samples")

    @router.get("")
    def list_samples(rid: UUID):
        load_requirement(rid)
        with closing(sqlite3.connect(database)) as conn, conn:
            prepare(conn)
            conn.row_factory = sqlite3.Row
            groups = []
            for row in conn.execute("SELECT id,platform,dataset,run,info,status,reason FROM sampled_sources WHERE rid=? ORDER BY rowid DESC", (str(rid),)):
                group = dict(row)
                group["images"] = []
                for item in conn.execute("SELECT id,file,boxes,review,note FROM sample_images WHERE sid=? ORDER BY rowid", (row["id"],)):
                    saved = conn.execute("SELECT payload FROM reviewed_geometry WHERE iid=?", (item["id"],)).fetchone()
                    group["images"].append({**dict(item), "boxes": json.loads(item["boxes"]),
                                            "edited": json.loads(saved[0]) if saved else None})
                groups.append(group)
            return groups

    @router.post("")
    async def sample(rid: UUID, candidate: Candidate):
        load_requirement(rid)
        existing = list_samples(rid)
        for group in existing:
            if (group["platform"], group["dataset"]) == (candidate.platform, candidate.dataset_id):
                return existing
        job = jobs.read(str(rid))
        if not job or not any(s["source"] == candidate.platform and any(r["dataset_id"] == candidate.dataset_id for r in s["results"]) for s in job["sources"]):
            raise HTTPException(404, "Ứng viên không thuộc lượt tìm của dataset này.")
        try:
            images, info = await asyncio.wait_for(get_sample(candidate.platform, candidate.dataset_id), timeout=65)
        except (httpx.HTTPError, ValueError, KeyError, asyncio.TimeoutError) as exc:
            raise HTTPException(502, "Không lấy được mẫu từ nguồn. Kiểm tra quyền truy cập hoặc thử lại.") from exc
        sid = str(uuid4())
        with closing(sqlite3.connect(database)) as conn, conn:
            inserted = conn.execute("INSERT OR IGNORE INTO sampled_sources(id,rid,platform,dataset,run,info) VALUES (?,?,?,?,?,?)",
                                    (sid, str(rid), candidate.platform, candidate.dataset_id, job["id"], info))
            if inserted.rowcount:
                conn.executemany("INSERT INTO sample_images(id,sid,file,boxes,data) VALUES (?,?,?,?,?)",
                                 [(str(uuid4()), sid, image["file"], json.dumps(image["boxes"]), image["data"]) for image in images])
        return list_samples(rid)

    @router.post("/audit")
    def audit(rid: UUID):
        groups = list_samples(rid)
        result = evaluate(str(rid), groups)
        if not result:
            raise HTTPException(409, "Cần ít nhất một ảnh đã xác nhận bbox.")
        with closing(sqlite3.connect(database)) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS annotation_audits (rid TEXT,version TEXT,payload TEXT,PRIMARY KEY(rid,version))")
            conn.execute("INSERT OR IGNORE INTO annotation_audits VALUES (?,?,?)", (str(rid),result["version"],json.dumps(result)))
            row = conn.execute("SELECT payload FROM annotation_audits WHERE rid=? AND version=?", (str(rid),result["version"])).fetchone()
        return json.loads(row[0])

    @router.get("/audit")
    def last_audit(rid: UUID):
        load_requirement(rid)
        with closing(sqlite3.connect(database)) as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='annotation_audits'").fetchone():
                return None
            row = conn.execute("SELECT payload FROM annotation_audits WHERE rid=? ORDER BY rowid DESC LIMIT 1", (str(rid),)).fetchone()
        return json.loads(row[0]) if row else None

    @router.put("/{sid}")
    def decide(rid: UUID, sid: UUID, decision: Decision):
        with closing(sqlite3.connect(database)) as conn, conn:
            prepare(conn)
            if decision.status == "accepted" and not conn.execute("SELECT 1 FROM sample_images WHERE sid=?", (str(sid),)).fetchone():
                raise HTTPException(422, "Cần ít nhất một ảnh mẫu đọc được.")
            if not conn.execute("UPDATE sampled_sources SET status=?,reason=? WHERE id=? AND rid=?",
                                (decision.status, decision.reason, str(sid), str(rid))).rowcount:
                raise HTTPException(404, "Không tìm thấy nguồn.")
        return list_samples(rid)

    @router.post("/{sid}/collect")
    async def collect(rid: UUID, sid: UUID):
        req = load_requirement(rid)["requirement"]
        def remaining(conn):
            used = conn.execute("SELECT COUNT(*) FROM sample_images JOIN sampled_sources ON sid=sampled_sources.id WHERE rid=? AND status='accepted'", (str(rid),)).fetchone()[0]
            return max(0, req["target_images"] - used)
        with closing(sqlite3.connect(database)) as conn:
            prepare(conn)
            row = conn.execute("SELECT platform,dataset FROM sampled_sources WHERE id=? AND rid=? AND status='accepted'", (str(sid),str(rid))).fetchone()
            if not row:
                raise HTTPException(409, "Cần chọn nguồn trước khi thu thập.")
            names = {r[0] for r in conn.execute("SELECT file FROM sample_images WHERE sid=?", (str(sid),))}
            limit = min(5, remaining(conn))
        if limit:
            try:
                images, info = await asyncio.wait_for(get_sample(*row, exclude=names, limit=limit), timeout=65)
            except (httpx.HTTPError, ValueError, KeyError, asyncio.TimeoutError) as exc:
                raise HTTPException(502, "Không tải được đợt ảnh này. Hãy thử lại.") from exc
            with closing(sqlite3.connect(database)) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                if not conn.execute("SELECT 1 FROM sampled_sources WHERE id=? AND status='accepted'",(str(sid),)).fetchone():
                    raise HTTPException(409, "Nguồn đã bị loại.")
                available = remaining(conn)
                for image in images:
                    if available and not conn.execute("SELECT 1 FROM sample_images WHERE sid=? AND file=?", (str(sid),image["file"])).fetchone():
                        conn.execute("INSERT INTO sample_images(id,sid,file,boxes,data) VALUES (?,?,?,?,?)",
                            (str(uuid4()),str(sid),image["file"],json.dumps(image["boxes"]),image["data"]))
                        available -= 1
                conn.execute("UPDATE sampled_sources SET info=? WHERE id=?", (info,str(sid)))
        return list_samples(rid)

    @router.get("/images/{iid}")
    def image(rid: UUID, iid: UUID):
        with closing(sqlite3.connect(database)) as conn:
            prepare(conn)
            row = conn.execute("SELECT data FROM sample_images JOIN sampled_sources ON sid=sampled_sources.id WHERE sample_images.id=? AND rid=?",
                               (str(iid), str(rid))).fetchone()
        if not row:
            raise HTTPException(404, "Ảnh không tồn tại.")
        return Response(row[0], media_type="image/jpeg")

    @router.put("/images/{iid}")
    def review(rid: UUID, iid: UUID, inspection: Inspection):
        req = load_requirement(rid)["requirement"]
        if inspection.status == "verified":
            if req["task_type"] == "object_detection" and (
                not inspection.boxes or any(b.label not in req["classes"] for b in inspection.boxes)
            ):
                raise HTTPException(422, "Chọn lớp mục tiêu và kiểm tra ít nhất một bbox.")
            if req["task_type"] == "classification" and inspection.class_label not in req["classes"]:
                raise HTTPException(422, "Chọn lớp trước khi xác nhận.")
            if req["task_type"] not in {"object_detection", "classification"}:
                raise HTTPException(422, "Cần kiểm định hình học tương ứng trước khi xác nhận.")
        with closing(sqlite3.connect(database)) as conn, conn:
            prepare(conn)
            if not conn.execute("""UPDATE sample_images SET review=?,note=? WHERE id=? AND sid IN
                (SELECT id FROM sampled_sources WHERE rid=? AND status='accepted')""",
                (inspection.status, inspection.note, str(iid), str(rid))).rowcount:
                raise HTTPException(409, "Chỉ duyệt được ảnh của nguồn đã chọn.")
            conn.execute("INSERT OR REPLACE INTO reviewed_geometry VALUES (?,?)",
                         (str(iid), inspection.model_dump_json(include={"boxes", "class_label"})))
        return list_samples(rid)

    return router

