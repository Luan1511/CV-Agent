"""The collection agent: discover → select → collect → check coverage → replan → finalize.

One asyncio task per run. Every step is persisted (RunStore), so a run can be paused, resumed
and survives a server restart. The user is only asked when the agent cannot decide alone
(``autonomy="ask"``: source approval and what to do when sources run out).
"""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import time
from collections import defaultdict
from pathlib import Path

from src.agent import replan
from src.agent.coverage import coverage
from src.agent.export import export_version
from src.agent.labeling import Labeler
from src.agent.spec import DatasetSpec, RunConfig
from src.agent.store import RunStore
from src.models.requirements import ClassTerms
from src.sources.discovery import Discovery, DiscoveryConfig
from src.sources.http import client
from src.sources.models import SourceCandidate
from src.vision.hashing import DuplicateIndex, from_signed, phash, to_signed
from src.vision.quality import assess

logger = logging.getLogger(__name__)

BATCH = 24
MIN_YIELD = 0.15          # A source whose accepted/fetched ratio drops below this is dropped.
YIELD_WINDOW = 40         # …once it has delivered at least this many photos.
MAX_REPLANS = 2
ACTIVE = ("candidate", "selected")


class RunManager:
    def __init__(self, store: RunStore, data_dir: Path, *, models=None, discovery_factory=None,
                 http_factory=client, provider=None):
        self.store = store
        self.data_dir = Path(data_dir)
        self.tasks: dict[str, asyncio.Task] = {}
        self.flags: dict[str, str] = {}
        self.listeners: dict[str, set[asyncio.Queue]] = defaultdict(set)
        self._models = models                # (relevance, detectors) or a callable producing them
        self._discovery_factory = discovery_factory or (lambda **kw: Discovery(self.data_dir, **kw))
        self._http_factory = http_factory
        self._provider = provider

    # ── Control ─────────────────────────────────────────────────────────────
    def create(self, record: dict, config: RunConfig) -> str:
        spec = DatasetSpec.from_requirement(record, config)
        if config.output_format in ("CSV", "ImageFolder") and spec.task_type != "classification":
            config.output_format = "COCO"
        run_id = self.store.create_run(spec.model_dump(), config.model_dump())
        self.start(run_id)
        return run_id

    def start(self, run_id: str) -> None:
        task = self.tasks.get(run_id)
        if task and not task.done():
            self.flags.pop(run_id, None)
            return
        self.flags.pop(run_id, None)
        self.tasks[run_id] = asyncio.create_task(self._run(run_id))

    def pause(self, run_id: str) -> None:
        self.flags[run_id] = "pause"

    def stop(self, run_id: str) -> None:
        self.flags[run_id] = "stop"
        run = self.store.run(run_id)
        if run and run["status"] in ("paused", "queued", "waiting"):
            task = self.tasks.get(run_id)
            if not task or task.done():
                self.store.set_status(run_id, "stopped")

    def recover(self) -> None:
        """Restart runs interrupted by a server restart."""
        for run in self.store.runs():
            if run["status"] in ("running", "queued", "waiting"):
                self.start(run["id"])

    async def close(self) -> None:
        for task in self.tasks.values():
            task.cancel()
        await asyncio.gather(*self.tasks.values(), return_exceptions=True)

    # ── Events ──────────────────────────────────────────────────────────────
    async def emit(self, run_id: str, kind: str, message: str, data: dict | None = None) -> None:
        event = self.store.add_event(run_id, kind, message, data)
        for queue in list(self.listeners[run_id]):
            if queue.qsize() < 1000:
                queue.put_nowait(event)

    def subscribe(self, run_id: str) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue()
        self.listeners[run_id].add(queue)
        return queue

    def unsubscribe(self, run_id: str, queue: asyncio.Queue) -> None:
        self.listeners[run_id].discard(queue)

    # ── Models (shared by all runs, loaded lazily) ──────────────────────────
    async def models(self):
        if callable(self._models):
            produced = self._models()
            self._models = await produced if inspect.isawaitable(produced) else produced
        if self._models is None:
            def load():
                from src.vision.detectors import Detectors
                from src.vision.relevance import RelevanceChecker, RelevanceModel
                detectors = Detectors()
                return RelevanceChecker(RelevanceModel(), detectors=detectors), detectors
            self._models = await asyncio.to_thread(load)
        return self._models

    # ── Decisions ───────────────────────────────────────────────────────────
    async def _ask(self, run_id: str, kind: str, question: str, options: list[dict]) -> str | None:
        decision_id = self.store.ask(run_id, kind, question, options)
        self.store.set_status(run_id, "waiting")
        await self.emit(run_id, "decision.asked", question, {"id": decision_id, "kind": kind, "options": options})
        while True:
            if self.flags.get(run_id) in ("stop", "pause"):
                return None
            answer = next((d["answer"] for d in self.store.decisions(run_id) if d["id"] == decision_id), None)
            if answer:
                self.store.set_status(run_id, "running")
                await self.emit(run_id, "decision.answered", f"Bạn chọn: {answer}", {"id": decision_id, "answer": answer})
                return answer
            await asyncio.sleep(1)

    # ── Source selection ────────────────────────────────────────────────────
    @staticmethod
    def _select(rows: list[dict], cov: dict) -> dict | None:
        missing = cov["missing"]
        total = sum(missing.values()) or 1
        best, best_value = None, 0.0
        for row in rows:
            if row["status"] not in ACTIVE:
                continue
            card = row["card"]
            if not card.get("inspected"):
                continue
            helps = sum(missing.get(name, 0) for name in set((card.get("class_map") or {}).values()))
            if not helps:
                continue
            value = card.get("score", 0) * (0.5 + 0.5 * helps / total)
            if row["key"] in cov["dominant"]:
                value *= 0.3          # Keep the dataset diverse; use a dominant source only as a last resort.
            if value > best_value:
                best, best_value = row, value
        return best

    # ── Main loop ───────────────────────────────────────────────────────────
    async def _run(self, run_id: str) -> None:
        run = self.store.run(run_id)
        if run is None:
            return
        spec, config, state = DatasetSpec(**run["spec"]), RunConfig(**run["config"]), run["state"]
        self.store.set_status(run_id, "running")
        resumed = bool(state.get("discovered"))
        await self.emit(run_id, "run.resumed" if resumed else "run.started",
                        ("Tiếp tục" if resumed else "Bắt đầu") + f" thu thập {spec.target_images} ảnh cho "
                        + ", ".join(spec.classes) + ".", {"spec": spec.model_dump(), "config": config.model_dump()})
        started = time.monotonic() - float(state.get("elapsed", 0))
        # Wall-clock anchor so the API can report live elapsed time between batches.
        state["elapsed_before"] = float(state.get("elapsed", 0))
        state["running_since"] = time.time()
        self.store.save_state(run_id, state)
        try:
            need_models = config.probe or config.auto_label
            relevance, detectors = await self.models() if need_models else (None, None)
            labeler = Labeler(detectors if config.auto_label else None, config.review_threshold, config.auto_label)
            async with self._http_factory() as http:
                samples: dict = {}
                if not state.get("discovered"):
                    samples = await self._discover(run_id, spec, config, state, http, relevance)
                    if config.autonomy == "ask":
                        top = [row["card"]["name"] for row in self.store.sources(run_id) if row["status"] in ACTIVE][:8]
                        answer = await self._ask(run_id, "approve_sources", "Bắt đầu thu thập từ các nguồn này?\n- "
                                                 + "\n- ".join(top), [{"id": "go", "label": "Thu thập"},
                                                                      {"id": "stop", "label": "Dừng"}])
                        if answer is None:
                            return await self._halt(run_id, state, started)
                        if answer == "stop":
                            self.flags[run_id] = "stop"
                terms = [ClassTerms(**item) for item in state["terms"]]
                duplicates = DuplicateIndex([from_signed(value) for value in self.store.phashes(run_id)])
                empty_rounds: dict[str, int] = defaultdict(int)
                while True:
                    flag = self.flags.get(run_id)
                    if flag == "pause":
                        return await self._halt(run_id, state, started)
                    if flag == "stop":
                        break
                    cov = coverage(spec, self.store.counts(run_id), config)
                    state["coverage"] = cov
                    if cov["done"]:
                        await self.emit(run_id, "coverage.done", "Đã đủ ảnh cho mọi lớp.", {"coverage": cov})
                        break
                    if time.monotonic() - started > config.budget.max_minutes * 60:
                        await self.emit(run_id, "budget.time", f"Hết ngân sách thời gian ({config.budget.max_minutes} phút).")
                        break
                    if state.get("downloads", 0) >= config.budget.max_downloads:
                        await self.emit(run_id, "budget.downloads", f"Đã tải tối đa {config.budget.max_downloads} ảnh.")
                        break
                    row = self._select(self.store.sources(run_id), cov)
                    if row is None:
                        if await self._replan(run_id, spec, config, state, http, relevance, terms, cov):
                            terms = [ClassTerms(**item) for item in state["terms"]]
                            continue
                        if config.autonomy == "ask":
                            answer = await self._ask(
                                run_id, "out_of_sources", "Đã hết nguồn nhưng còn thiếu: " + ", ".join(
                                    f"{k} ({v})" for k, v in cov["missing"].items()) + ". Bạn muốn làm gì?",
                                [{"id": "finish", "label": "Chốt dataset hiện tại"}, {"id": "stop", "label": "Dừng"}])
                            if answer is None:
                                return await self._halt(run_id, state, started)
                        await self.emit(run_id, "sources.exhausted", "Không còn nguồn phù hợp; chốt dataset hiện có.",
                                        {"coverage": cov})
                        break
                    await self._collect(run_id, row, spec, config, state, http, relevance, labeler, terms,
                                        duplicates, samples, cov, empty_rounds)
                    state["elapsed"] = time.monotonic() - started
                    self.store.save_state(run_id, state)
            await self._finish(run_id, spec, config, state, started)
        except asyncio.CancelledError:
            state["elapsed"] = time.monotonic() - started
            self.store.save_state(run_id, state)
            raise
        except Exception as exc:
            logger.exception("Run %s failed", run_id)
            self.store.set_status(run_id, "failed", f"{type(exc).__name__}: {exc}"[:500])
            await self.emit(run_id, "run.failed", f"Lỗi: {type(exc).__name__}: {str(exc)[:300]}")

    async def _halt(self, run_id: str, state: dict, started: float) -> None:
        state["elapsed"] = time.monotonic() - started
        self.store.save_state(run_id, state)
        if self.flags.get(run_id) == "stop":
            self.store.set_status(run_id, "stopped")
            await self.emit(run_id, "run.stopped", "Đã dừng.")
        else:
            self.store.set_status(run_id, "paused")
            await self.emit(run_id, "run.paused", "Đã tạm dừng; có thể tiếp tục bất cứ lúc nào.")
        self.flags.pop(run_id, None)

    async def _discover(self, run_id, spec, config, state, http, relevance) -> dict:
        async def emit(kind, message, data):
            await self.emit(run_id, kind, message, data)

        discovery = self._discovery_factory(relevance=relevance if config.probe else None, emit=emit)
        result = await discovery.run(spec.requirement, DiscoveryConfig(
            use_reference=config.use_reference, use_registries=config.use_registries, use_web=config.use_web,
            probe=config.probe), http)
        kept = [item for item in result.candidates if item.inspected]
        self.store.save_sources(run_id, kept)
        state.update(discovered=True, terms=[item.model_dump() for item in result.terms],
                     known_keys=[item.key for item in result.candidates], replans=0)
        self.store.save_state(run_id, state)
        usable = result.ranked()
        await self.emit(run_id, "plan", f"Kế hoạch: {len(usable)} nguồn dùng được, ưu tiên "
                        + ", ".join(item.name for item in usable[:3]) + ".",
                        {"sources": [item.card() for item in usable[:12]]})
        return dict(result.samples)

    async def _replan(self, run_id, spec, config, state, http, relevance, terms, cov) -> bool:
        if state.get("replans", 0) >= MAX_REPLANS or not cov["missing"]:
            return False
        state["replans"] = state.get("replans", 0) + 1
        short = list(cov["missing"])
        new_terms, how = await replan.propose(terms, short, self._provider)
        if not new_terms:
            return False
        await self.emit(run_id, "replan", f"Lần lập lại kế hoạch {state['replans']} ({'LLM' if how == 'llm' else 'mở rộng cố định'}): "
                        + "; ".join(f"{t.name}: {', '.join(t.synonyms[:4])}" for t in new_terms),
                        {"terms": [t.model_dump() for t in new_terms], "method": how})

        async def emit(kind, message, data):
            await self.emit(run_id, kind, message, data)

        discovery = self._discovery_factory(relevance=relevance if config.probe else None, emit=emit)
        result = await discovery.run(spec.requirement, DiscoveryConfig(
            use_reference=False, use_registries=config.use_registries, use_web=config.use_web, probe=config.probe),
            http, terms=new_terms, exclude=set(state.get("known_keys", [])))
        fresh = [item for item in result.candidates if item.inspected]
        self.store.save_sources(run_id, fresh, offset=len(self.store.sources(run_id)))
        merged = {t.name: t for t in terms}
        merged.update({t.name: t for t in new_terms})
        state["terms"] = [merged[t.name].model_dump() for t in terms]
        state["known_keys"] = list({*state.get("known_keys", []), *(item.key for item in result.candidates)})
        self.store.save_state(run_id, state)
        return bool(result.ranked())

    async def _collect(self, run_id, row, spec, config, state, http, relevance, labeler, terms, duplicates,
                       samples, cov, empty_rounds) -> None:
        candidate = SourceCandidate.model_validate_json(self._candidate_json(run_id, row["key"]))
        key = candidate.key
        adapter = self._discovery_factory(relevance=None, emit=None).adapter(candidate)
        wanted = sum(cov["missing"].get(name, 0) for name in set(candidate.class_map.values()))
        limit = max(4, min(BATCH, int(wanted * 1.5) + 2))
        if row["status"] == "candidate":
            self.store.update_source(run_id, key, status="selected")
            await self.emit(run_id, "source.selected", f"Thu thập từ {candidate.name} (điểm {candidate.score:.2f}).",
                            {"source": row["card"]})
        if key in samples:
            images, cursor = samples.pop(key)
            message = "Dùng ảnh mẫu đã tải khi thăm dò."
        else:
            try:
                fetched = await asyncio.wait_for(adapter.fetch(http, candidate, terms, row["cursor"], limit,
                                                               self.store.refs(run_id, key)), 300)
            except Exception as exc:
                self.store.update_source(run_id, key, status="failed", note=f"{type(exc).__name__}")
                await self.emit(run_id, "source.failed", f"{candidate.name}: lỗi khi tải ({type(exc).__name__}); bỏ nguồn.")
                return
            images, cursor, message = fetched.images, fetched.cursor, fetched.message
        self.store.update_source(run_id, key, cursor=cursor)
        state["downloads"] = state.get("downloads", 0) + len(images)
        if not images:
            empty_rounds[key] += 1
            if cursor is None or empty_rounds[key] >= 3:
                self.store.update_source(run_id, key, status="exhausted", note="Hết ảnh.")
                await self.emit(run_id, "source.exhausted", f"{candidate.name}: hết ảnh dùng được. {message}")
            return

        kept, counts = [], defaultdict(int)
        for image in images:
            sha = hashlib.sha256(image.data).hexdigest()
            if self.store.has_sha(run_id, sha):
                counts["duplicate"] += 1
                continue
            quality = await asyncio.to_thread(assess, image.data)
            if not quality.ok:
                self.store.add_item(run_id, data=None, sha=sha, source_key=key, ref=image.ref, status="rejected",
                                    label_method="none", reason=quality.reason, detail={"quality": quality.record()})
                counts["quality"] += 1
                continue
            value = await asyncio.to_thread(phash, image.data)
            if duplicates.find(value) is not None:
                self.store.add_item(run_id, data=None, sha=sha, source_key=key, ref=image.ref, status="rejected",
                                    label_method="none", reason="Gần trùng ảnh đã có.", phash=to_signed(value))
                counts["near_duplicate"] += 1
                continue
            duplicates.add(value)
            kept.append((image, sha, value))

        verdicts = None
        unlabelled = (candidate.kind == "image_search" or candidate.label_type not in ("bbox", "class_label")
                      or candidate.access.get("guess_labels"))
        if kept and relevance is not None and unlabelled:
            verdicts = await relevance.check([image.data for image, _, _ in kept], terms)
        results = await labeler.label_batch([image for image, _, _ in kept], candidate, terms, spec.task_type,
                                            verdicts) if kept else []
        for (image, sha, value), result in zip(kept, results):
            self.store.add_item(
                run_id, data=image.data, sha=sha, source_key=key, ref=image.ref, status=result.status,
                label_method=result.method, boxes=result.boxes, class_label=result.class_label,
                classes=result.classes, reason=result.reason, disagreement=result.disagreement,
                phash=to_signed(value), width=image.width, height=image.height, license=image.license,
                origin_url=image.origin_url, detail=result.detail)
            counts[result.status] += 1
        fetched_n = len(images)
        self.store.bump_source(run_id, key, fetched_n, counts["accepted"], fetched_n - counts["accepted"] - counts["review"])
        source = next(item for item in self.store.sources(run_id) if item["key"] == key)
        if source["fetched"] >= YIELD_WINDOW and (source["accepted"] + 0.5 * self._review(run_id, key)) / source["fetched"] < MIN_YIELD:
            self.store.update_source(run_id, key, status="exhausted", note="Tỉ lệ ảnh dùng được thấp.")
            await self.emit(run_id, "source.dropped", f"Bỏ {candidate.name}: chỉ {source['accepted']}/{source['fetched']} "
                            "ảnh dùng được.", {"key": key})
        elif cursor is None:
            self.store.update_source(run_id, key, status="exhausted", note="Đã dùng hết nguồn.")
        cov_after = coverage(spec, self.store.counts(run_id), config)
        await self.emit(run_id, "batch", f"{candidate.name}: +{counts['accepted']} nhận, {counts['review']} chờ duyệt, "
                        f"{counts['rejected'] + counts['quality'] + counts['near_duplicate']} loại "
                        f"({counts['quality']} chất lượng, {counts['near_duplicate']} trùng). "
                        f"Tổng {cov_after['accepted']}/{spec.target_images}.",
                        {"source": key, "counts": dict(counts), "coverage": cov_after})

    def _review(self, run_id: str, key: str) -> int:
        return len(self.store._all("SELECT id FROM run_items WHERE run_id=? AND source_key=? AND status='review'",
                                   (run_id, key)))

    def _candidate_json(self, run_id: str, key: str) -> str:
        row = self.store._one("SELECT candidate FROM run_sources WHERE run_id=? AND key=?", (run_id, key))
        return row["candidate"]

    async def _finish(self, run_id, spec, config, state, started) -> None:
        stopped = self.flags.pop(run_id, None) == "stop"
        state["elapsed"] = time.monotonic() - started
        self.store.save_state(run_id, state)
        counts = self.store.counts(run_id)
        if counts["status"].get("accepted", 0):
            version, path, summary = await asyncio.to_thread(export_version, self.store, run_id, spec, config.output_format)
            await self.emit(run_id, "version.created", f"Đã xuất phiên bản v{version} ({config.output_format}): "
                            + ", ".join(f"{k} {v}" for k, v in summary["splits"].items()) + ".",
                            {"version": version, "path": path, "summary": summary})
        cov = coverage(spec, counts, config)
        self.store.set_status(run_id, "stopped" if stopped else "completed")
        await self.emit(run_id, "run.finished", ("Đã dừng" if stopped else "Hoàn tất") +
                        f": {cov['accepted']} ảnh nhận, {cov['review']} chờ duyệt, {cov['rejected']} bị loại.",
                        {"coverage": cov})
