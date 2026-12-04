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
from src.api.annotation_audit import audit_inputs, audit_version, evaluate
from src.services.image_relevance import Relevance, RelevanceChecker, pending_relevance, target_boxes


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


class RelevanceReview(BaseModel):
    status: Literal["matched", "rejected"]
    class_label: str | None = Field(default=None, max_length=150)


def prepare(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS sampled_sources (
        id TEXT PRIMARY KEY, rid TEXT, platform TEXT, dataset TEXT, run TEXT, info TEXT,
        status TEXT DEFAULT 'sampled', reason TEXT DEFAULT '', UNIQUE(rid, platform, dataset))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS sample_images (
        id TEXT PRIMARY KEY, sid TEXT, file TEXT, boxes TEXT, data BLOB,
        review TEXT DEFAULT 'pending', note TEXT DEFAULT '')""")


    conn.execute("""CREATE TABLE IF NOT EXISTS reviewed_geometry (
        iid TEXT PRIMARY KEY, payload TEXT NOT NULL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS sample_relevance (
        iid TEXT PRIMARY KEY, status TEXT NOT NULL, method TEXT NOT NULL,
        matched_classes TEXT NOT NULL, reason TEXT NOT NULL, included INTEGER NOT NULL DEFAULT 0)""")


# Keep manually verified records from databases created before the relevance check.
INCLUDED = """(r.status='matched' AND r.included=1
               OR r.iid IS NULL AND i.review='verified') AND i.review!='irrelevant'"""


def insert_relevance(conn, iid: str, assessment: Relevance):
    conn.execute("""INSERT INTO sample_relevance (iid,status,method,matched_classes,reason)
        VALUES (?,?,?,?,?) ON CONFLICT(iid) DO UPDATE SET status=excluded.status,
        method=excluded.method, matched_classes=excluded.matched_classes, reason=excluded.reason,
        included=CASE WHEN excluded.status='matched' THEN sample_relevance.included ELSE 0 END""",
        (iid, assessment.status, assessment.method, json.dumps(assessment.matched_classes, ensure_ascii=False), assessment.reason))


def store_images(conn, sid: str, images: list[dict], assessments: list[Relevance]):
    previous = {row[0] for row in conn.execute("SELECT file FROM sample_images WHERE sid=?", (sid,))}
    for image, assessment in zip(images, assessments, strict=True):
        if image["file"] in previous:
            continue
        iid = str(uuid4())
        conn.execute("INSERT INTO sample_images(id,sid,file,boxes,data) VALUES (?,?,?,?,?)",
                     (iid, sid, image["file"], json.dumps(image["boxes"]), image["data"]))
        insert_relevance(conn, iid, assessment)
        previous.add(image["file"])


def remaining_capacity(conn, rid: str, target: int) -> int:
    count = conn.execute(f"""SELECT COUNT(*) FROM sample_images i
        JOIN sampled_sources s ON s.id=i.sid LEFT JOIN sample_relevance r ON r.iid=i.id
        WHERE s.rid=? AND s.status='accepted' AND ({INCLUDED})""", (rid,)).fetchone()[0]
    return max(0, target - count)


def include_matches(conn, rid: str, sid: str, target: int):
    conn.execute("""UPDATE sample_relevance SET included=1 WHERE iid IN (
        SELECT i.id FROM sample_images i JOIN sample_relevance r ON r.iid=i.id
        WHERE i.sid=? AND r.status='matched' AND r.included=0 AND i.review!='irrelevant'
        ORDER BY i.rowid LIMIT ?)""", (sid, remaining_capacity(conn, rid, target)))


def sample_routes(database, load_requirement, jobs):
    router = APIRouter(prefix="/api/requirements/{rid}/samples")
    checker = RelevanceChecker()

    @router.get("")
    def list_samples(rid: UUID):
        classes = load_requirement(rid)["requirement"]["classes"]
        with closing(sqlite3.connect(database)) as conn, conn:
            prepare(conn)
            conn.row_factory = sqlite3.Row
            groups = []
            for row in conn.execute("SELECT id,platform,dataset,run,info,status,reason FROM sampled_sources WHERE rid=? ORDER BY rowid DESC", (str(rid),)):
                group = dict(row)
                group["images"] = []
                for item in conn.execute(f"""SELECT i.id,i.file,i.boxes,i.review,i.note,g.payload,
                    r.status,r.method,r.matched_classes,r.reason,({INCLUDED}) AS included
                    FROM sample_images i LEFT JOIN reviewed_geometry g ON g.iid=i.id
                    LEFT JOIN sample_relevance r ON r.iid=i.id WHERE i.sid=? ORDER BY i.rowid""", (row["id"],)):
                    boxes = json.loads(item["boxes"])
                    edited = json.loads(item["payload"]) if item["payload"] else None
                    if item["review"] == "irrelevant":
                        relevance = Relevance("rejected", "manual", reason="Đã đánh dấu sai lớp khi duyệt.")
                    elif item["status"]:
                        relevance = Relevance(item["status"], item["method"], json.loads(item["matched_classes"]), item["reason"])
                    elif item["review"] == "verified":
                        relevance = Relevance("matched", "manual", reason="Nhãn đã được duyệt.")
                    else:
                        relevance = pending_relevance()
                    group["images"].append({
                        "id": item["id"], "file": item["file"], "boxes": boxes,
                        "target_boxes": target_boxes(boxes, classes), "edited": edited,
                        "review": item["review"], "note": item["note"], "relevance": relevance.record(),
                        "included": group["status"] == "accepted" and bool(item["included"]),
                    })
                groups.append(group)
            return groups

    @router.post("")
    async def sample(rid: UUID, candidate: Candidate):
        req = load_requirement(rid)["requirement"]
        existing = list_samples(rid)
        previous = next((group for group in existing if
                         (group["platform"], group["dataset"]) == (candidate.platform, candidate.dataset_id)), None)
        if previous and previous["images"]:
            return existing
        job = jobs.read(str(rid))
        if not previous and (not job or not any(s["source"] == candidate.platform and any(r["dataset_id"] == candidate.dataset_id for r in s["results"]) for s in job["sources"])):
            raise HTTPException(404, "Ứng viên không thuộc lượt tìm của dataset này.")
        try:
            images, info = await asyncio.wait_for(get_sample(candidate.platform, candidate.dataset_id), timeout=65)
        except (httpx.HTTPError, ValueError, KeyError, asyncio.TimeoutError) as exc:
            raise HTTPException(502, "Không lấy được mẫu từ nguồn. Kiểm tra quyền truy cập hoặc thử lại.") from exc
        assessments = await checker.check(images, req["classes"])
        with closing(sqlite3.connect(database)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("INSERT OR IGNORE INTO sampled_sources(id,rid,platform,dataset,run,info) VALUES (?,?,?,?,?,?)",
                         (str(uuid4()), str(rid), candidate.platform, candidate.dataset_id,
                          previous["run"] if previous else job["id"], info))
            sid = conn.execute("SELECT id FROM sampled_sources WHERE rid=? AND platform=? AND dataset=?",
                               (str(rid), candidate.platform, candidate.dataset_id)).fetchone()[0]
            if not conn.execute("SELECT 1 FROM sample_images WHERE sid=? LIMIT 1", (sid,)).fetchone():
                store_images(conn, sid, images, assessments)
                conn.execute("UPDATE sampled_sources SET info=? WHERE id=?", (info, sid))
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
        return {**json.loads(row[0]), "is_current": True}

    @router.get("/audit")
    def last_audit(rid: UUID):
        load_requirement(rid)
        with closing(sqlite3.connect(database)) as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='annotation_audits'").fetchone():
                return None
            row = conn.execute("SELECT payload FROM annotation_audits WHERE rid=? ORDER BY rowid DESC LIMIT 1", (str(rid),)).fetchone()
        if row is None:
            return None
        result = json.loads(row[0])
        current_version = audit_version(audit_inputs(list_samples(rid)))
        return {**result, "is_current": result["version"] == current_version}

    @router.put("/{sid}")
    def decide(rid: UUID, sid: UUID, decision: Decision):
        req = load_requirement(rid)["requirement"]
        with closing(sqlite3.connect(database)) as conn, conn:
            prepare(conn)
            conn.execute("BEGIN IMMEDIATE")
            group = conn.execute("SELECT status FROM sampled_sources WHERE id=? AND rid=?", (str(sid), str(rid))).fetchone()
            if group is None:
                raise HTTPException(404, "Không tìm thấy nguồn.")
            if decision.status == "accepted":
                eligible = conn.execute("""SELECT 1 FROM sample_images i LEFT JOIN sample_relevance r ON r.iid=i.id
                    WHERE i.sid=? AND i.review!='irrelevant' AND
                    (r.status='matched' OR r.iid IS NULL AND i.review='verified') LIMIT 1""", (str(sid),)).fetchone()
                if not eligible:
                    raise HTTPException(422, "Cần ít nhất một ảnh đã xác nhận đúng lớp.")
                if group[0] != "accepted":
                    if not remaining_capacity(conn, str(rid), req["target_images"]):
                        raise HTTPException(409, "Đã đủ số ảnh mục tiêu.")
                    conn.execute("""INSERT OR IGNORE INTO sample_relevance (iid,status,method,matched_classes,reason)
                        SELECT id,'matched','manual','[]','Nhãn đã được duyệt.' FROM sample_images
                        WHERE sid=? AND review='verified'""", (str(sid),))
            conn.execute("UPDATE sampled_sources SET status=?,reason=? WHERE id=?",
                         (decision.status, decision.reason, str(sid)))
            if decision.status == "accepted":
                include_matches(conn, str(rid), str(sid), req["target_images"])
            else:
                conn.execute("UPDATE sample_relevance SET included=0 WHERE iid IN (SELECT id FROM sample_images WHERE sid=?)", (str(sid),))
        return list_samples(rid)

    @router.post("/{sid}/recheck")
    async def recheck(rid: UUID, sid: UUID):
        req = load_requirement(rid)["requirement"]
        with closing(sqlite3.connect(database)) as conn, conn:
            prepare(conn)
            conn.row_factory = sqlite3.Row
            if not conn.execute("SELECT 1 FROM sampled_sources WHERE id=? AND rid=?", (str(sid), str(rid))).fetchone():
                raise HTTPException(404, "Không tìm thấy nguồn.")
            rows = conn.execute("""SELECT i.id,i.data,i.boxes FROM sample_images i
                LEFT JOIN sample_relevance r ON r.iid=i.id WHERE i.sid=?
                AND i.review NOT IN ('verified','irrelevant') AND (r.iid IS NULL OR r.status='needs_review')
                ORDER BY i.rowid LIMIT 5""", (str(sid),)).fetchall()
        images = [{"data": row["data"], "boxes": json.loads(row["boxes"])} for row in rows]
        assessments = await checker.check(images, req["classes"])
        with closing(sqlite3.connect(database)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            for row, assessment in zip(rows, assessments, strict=True):
                still_pending = conn.execute("""SELECT 1 FROM sample_images i LEFT JOIN sample_relevance r ON r.iid=i.id
                    WHERE i.id=? AND i.review NOT IN ('verified','irrelevant') AND
                    (r.iid IS NULL OR r.status='needs_review')""", (row["id"],)).fetchone()
                if still_pending:
                    insert_relevance(conn, row["id"], assessment)
            if conn.execute("SELECT 1 FROM sampled_sources WHERE id=? AND status='accepted'", (str(sid),)).fetchone():
                include_matches(conn, str(rid), str(sid), req["target_images"])
        return list_samples(rid)

    @router.put("/images/{iid}/relevance")
    def review_relevance(rid: UUID, iid: UUID, decision: RelevanceReview):
        req = load_requirement(rid)["requirement"]
        classes = req["classes"]
        label = decision.class_label
        if decision.status == "matched":
            if label is None and len(classes) == 1:
                label = classes[0]
            if label not in classes:
                raise HTTPException(422, "Chọn lớp mục tiêu có trong ảnh.")
        evidence = Relevance(decision.status, "manual",
                             [label] if decision.status == "matched" else [],
                             "Đã kiểm tra chủ đề bằng tay.")
        with closing(sqlite3.connect(database)) as conn, conn:
            prepare(conn)
            conn.execute("BEGIN IMMEDIATE")
            group = conn.execute("""SELECT i.sid,s.status,i.review FROM sample_images i
                JOIN sampled_sources s ON s.id=i.sid WHERE i.id=? AND s.rid=?""", (str(iid), str(rid))).fetchone()
            if group is None:
                raise HTTPException(404, "Ảnh không tồn tại.")
            if decision.status == "rejected":
                conn.execute("UPDATE sample_images SET review='irrelevant' WHERE id=?", (str(iid),))
            elif group[2] == "irrelevant":
                conn.execute("UPDATE sample_images SET review='pending' WHERE id=?", (str(iid),))
            insert_relevance(conn, str(iid), evidence)
            if decision.status == "matched" and group[1] == "accepted":
                include_matches(conn, str(rid), group[0], req["target_images"])
        return list_samples(rid)

    @router.post("/{sid}/collect")
    async def collect(rid: UUID, sid: UUID):
        req = load_requirement(rid)["requirement"]
        with closing(sqlite3.connect(database)) as conn, conn:
            prepare(conn)
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT platform,dataset FROM sampled_sources WHERE id=? AND rid=? AND status='accepted'", (str(sid), str(rid))).fetchone()
            if not row:
                raise HTTPException(409, "Cần chọn nguồn trước khi thu thập.")
            include_matches(conn, str(rid), str(sid), req["target_images"])
            names = {r[0] for r in conn.execute("SELECT file FROM sample_images WHERE sid=?", (str(sid),))}
            limit = min(5, remaining_capacity(conn, str(rid), req["target_images"]))
        if limit:
            try:
                images, info = await asyncio.wait_for(get_sample(*row, exclude=names, limit=limit), timeout=65)
            except (httpx.HTTPError, ValueError, KeyError, asyncio.TimeoutError) as exc:
                raise HTTPException(502, "Không tải được đợt ảnh này. Hãy thử lại.") from exc
            assessments = await checker.check(images, req["classes"])
            with closing(sqlite3.connect(database)) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                if not conn.execute("SELECT 1 FROM sampled_sources WHERE id=? AND status='accepted'", (str(sid),)).fetchone():
                    raise HTTPException(409, "Nguồn đã bị loại.")
                store_images(conn, str(sid), images, assessments)
                include_matches(conn, str(rid), str(sid), req["target_images"])
                conn.execute("UPDATE sampled_sources SET info=? WHERE id=?", (info, str(sid)))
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
            if req["task_type"] == "object_detection":
                tolerance = 1e-6
                if any(not (
                    b.w / 2 - tolerance <= b.x <= 1 - b.w / 2 + tolerance
                    and b.h / 2 - tolerance <= b.y <= 1 - b.h / 2 + tolerance
                ) for b in inspection.boxes):
                    raise HTTPException(422, "Khung phải nằm trong ảnh. Hãy chỉnh tâm hoặc kích thước.")
            if req["task_type"] == "classification" and inspection.class_label not in req["classes"]:
                raise HTTPException(422, "Chọn lớp trước khi xác nhận.")
            if req["task_type"] not in {"object_detection", "classification"}:
                raise HTTPException(422, "Cần kiểm định hình học tương ứng trước khi xác nhận.")
        with closing(sqlite3.connect(database)) as conn, conn:
            prepare(conn)
            conn.execute("BEGIN IMMEDIATE")
            if not conn.execute(f"""SELECT 1 FROM sample_images i JOIN sampled_sources s ON s.id=i.sid
                LEFT JOIN sample_relevance r ON r.iid=i.id WHERE i.id=? AND s.rid=?
                AND s.status='accepted' AND ({INCLUDED})""", (str(iid), str(rid))).fetchone():
                raise HTTPException(409, "Chỉ duyệt nhãn cho ảnh đã đưa vào dataset.")
            conn.execute("UPDATE sample_images SET review=?,note=? WHERE id=?",
                         (inspection.status, inspection.note, str(iid)))
            if inspection.status == "irrelevant":
                insert_relevance(conn, str(iid), Relevance("rejected", "manual", reason="Đã đánh dấu sai lớp khi duyệt."))
            elif not conn.execute(
                "SELECT 1 FROM sample_relevance WHERE iid=?", (str(iid),)
            ).fetchone():
                # Preserve the membership of legacy rows when they are edited again.
                insert_relevance(conn, str(iid), Relevance("matched", "manual", reason="Nhãn đã được duyệt."))
                conn.execute("UPDATE sample_relevance SET included=1 WHERE iid=?", (str(iid),))
            conn.execute("INSERT OR REPLACE INTO reviewed_geometry VALUES (?,?)",
                         (str(iid), inspection.model_dump_json(include={"boxes", "class_label"})))
        return list_samples(rid)

    return router

