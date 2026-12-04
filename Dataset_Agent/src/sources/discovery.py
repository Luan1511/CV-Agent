"""Find, verify and rank sources for a requirement.

reference ontologies → registry search → cheap prior ranking → inspect top K (schema, class names)
→ probe top M (download a few photos, check them with the relevance model) → score.

Each stage can be switched off (``DiscoveryConfig``) so the evaluation can measure what it adds.
"""
from __future__ import annotations

import asyncio
import inspect as pyinspect
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from src.core.terms import mentions, normalize, registry_queries, resolve_terms
from src.models.requirements import ClassTerms
from src.sources import huggingface, kaggle, scoring
from src.sources.http import client
from src.sources.huggingface import HuggingFaceAdapter
from src.sources.kaggle import KaggleAdapter
from src.sources.models import SourceCandidate, SourceImage
from src.sources.reference import ReferenceAdapter
from src.sources.web_images import WebImageAdapter

logger = logging.getLogger(__name__)
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@dataclass
class DiscoveryConfig:
    use_reference: bool = True
    use_registries: bool = True
    use_web: bool = True
    probe: bool = True
    platforms: tuple[str, ...] = ("huggingface", "kaggle")
    queries_per_platform: int = 6
    inspect_top: int = 16        # per registry platform
    probe_top: int = 8
    probe_images: int = 8


@dataclass
class DiscoveryResult:
    terms: list[ClassTerms]
    candidates: list[SourceCandidate]
    samples: dict[str, tuple[list[SourceImage], dict | None]] = field(default_factory=dict)

    def ranked(self) -> list[SourceCandidate]:
        """Verified sources only: an uninspected search hit is not evidence of anything."""
        return [item for item in self.candidates if item.status != "rejected" and item.inspected]


class Discovery:
    def __init__(self, data_dir: Path | None = None, relevance=None, adapters: dict | None = None,
                 emit: Callable[[str, str, dict], object] | None = None):
        self.data_dir = Path(data_dir or DATA_DIR)
        self.relevance = relevance
        web = WebImageAdapter()
        reference = ReferenceAdapter(self.data_dir)
        self.adapters = {"huggingface": HuggingFaceAdapter(), "kaggle": KaggleAdapter(),
                         "open_images": reference, "coco": reference, "openverse": web, "wikimedia": web,
                         **(adapters or {})}
        self._emit = emit

    def adapter(self, candidate: SourceCandidate):
        return self.adapters[candidate.platform]

    async def emit(self, kind: str, message: str, data: dict | None = None) -> None:
        if self._emit is None:
            return
        result = self._emit(kind, message, data or {})
        if pyinspect.isawaitable(result):
            await result

    # ── Stages ──────────────────────────────────────────────────────────────
    async def _registry_search(self, http, terms: list[ClassTerms], task_type: str,
                               config: DiscoveryConfig) -> list[SourceCandidate]:
        gate = asyncio.Semaphore(4)
        found: dict[str, SourceCandidate] = {}

        async def one(platform: str, query: str):
            async with gate:
                try:
                    return platform, query, await self.adapters[platform].search(http, query, task_type)
                except (httpx.HTTPError, ValueError) as exc:
                    logger.warning("%s search failed (%s)", platform, type(exc).__name__)
                    return platform, query, []

        jobs = [one(platform, query) for platform in config.platforms
                for query in registry_queries(terms, task_type, platform, config.queries_per_platform)]
        for platform, query, results in await asyncio.gather(*jobs):
            for item in results:
                known = found.get(item.key)
                if known:
                    known.queries = list(dict.fromkeys([*known.queries, query]))
                    known.access.setdefault("filters", []).extend(item.access.get("filters", []))
                else:
                    found[item.key] = item
        await self.emit("discovery.search", f"Tìm được {len(found)} dataset trên "
                        + ", ".join(config.platforms) + ".", {"count": len(found)})
        return list(found.values())

    @staticmethod
    def _prior(candidate: SourceCandidate, terms: list[ClassTerms], task_type: str) -> float:
        module = huggingface if candidate.platform == "huggingface" else kaggle
        value = module.prior(candidate, task_type)
        text = f"{candidate.name} {candidate.description} {' '.join(candidate.tags)}"
        value += 1.5 * sum(1 for item in terms if mentions(text, item)) / max(1, len(terms))
        value += 0.3 * (len(candidate.queries) - 1)
        # Registries match substrings ("pho" finds "photos"): reward a whole-word hit in the name,
        # penalise results where no query appears as whole words anywhere.
        name = f" {normalize(candidate.name)} "
        haystack = f" {normalize(text)} "
        queries = [f" {normalize(query)} " for query in candidate.queries]
        if any(query in name for query in queries):
            value += 1.0
        elif not any(query in haystack for query in queries):
            value -= 1.5
        context = {normalize(word) for item in terms for word in item.context}
        if any(f" {word} " in haystack for word in context if word):
            value += 0.5
        return round(value, 3)

    async def _inspect(self, http, candidates: list[SourceCandidate], terms, task_type: str) -> None:
        gate = asyncio.Semaphore(4)

        async def one(candidate: SourceCandidate):
            async with gate:
                try:
                    await asyncio.wait_for(self.adapter(candidate).inspect(http, candidate, terms, task_type), 240)
                except Exception as exc:  # One broken source must not stop discovery.
                    logger.warning("Inspect %s failed (%s)", candidate.key, type(exc).__name__)
                    candidate.inspected = True
                    candidate.status = "failed"
                    candidate.reject(f"Không kiểm tra được nguồn ({type(exc).__name__}).")
            await self.emit("discovery.inspect", f"{candidate.name}: "
                            + ("loại — " + candidate.reject_reason if candidate.status == "rejected"
                               else f"nhãn {candidate.label_type}, lớp khớp {candidate.class_map}"),
                            {"source": candidate.card()})

        await asyncio.gather(*(one(item) for item in candidates))

    async def _probe(self, http, candidate: SourceCandidate, terms, config: DiscoveryConfig, result: DiscoveryResult):
        try:
            fetched = await asyncio.wait_for(self.adapter(candidate).fetch(
                http, candidate, terms, None, config.probe_images), 240)
        except Exception as exc:
            candidate.reject(f"Không tải được ảnh mẫu ({type(exc).__name__}).")
            return
        images = fetched.images
        if not images:
            candidate.reject("Không tải được ảnh mẫu: " + (fetched.message or "nguồn trống."))
            return
        result.samples[candidate.key] = (images, fetched.cursor)
        probe = {"n": len(images), "message": fetched.message}
        if candidate.label_type == "bbox":
            labelled = sum(1 for image in images if image.boxes)
            probe["labelled"] = labelled
        if self.relevance is not None:
            verdicts = await self.relevance.check([image.data for image in images], terms)
            relevant = sum(1 for item in verdicts if item.status == "relevant")
            probe |= {"relevant": relevant, "uncertain": sum(1 for v in verdicts if v.status == "uncertain"),
                      "rate": round(relevant / len(images), 3)}
            candidate.note("probe", f"{relevant}/{len(images)} ảnh mẫu đúng lớp (SigLIP).",
                           ok=relevant / len(images) >= scoring.MIN_PROBE_RATE, value=relevant / len(images))
        candidate.probe = probe

    async def probe_stage(self, http, pool: list[SourceCandidate], terms, config: DiscoveryConfig,
                          result: DiscoveryResult, task_type: str) -> None:
        """Download a few photos from the best inspected sources and rescore with what they show."""
        live = sorted((item for item in pool if item.status != "rejected" and item.inspected),
                      key=lambda item: item.score, reverse=True)
        targets = live[:config.probe_top]
        # Always probe at least one image-search query per class; they fill uncovered classes.
        for name in {t.name for t in terms}:
            extra = next((item for item in live if item.kind == "image_search"
                          and item.access.get("target") == name and item not in targets), None)
            if extra and not any(item.kind == "image_search" and item.access.get("target") == name
                                 for item in targets):
                targets.append(extra)
        gate = asyncio.Semaphore(3)

        async def probe(item):
            async with gate:
                await self._probe(http, item, terms, config, result)
            await self.emit("discovery.probe", f"{item.name}: "
                            + (item.reject_reason if item.status == "rejected"
                               else f"{(item.probe or {}).get('relevant', '?')}/{(item.probe or {}).get('n')} ảnh đúng lớp"),
                            {"source": item.card()})

        await asyncio.gather(*(probe(item) for item in targets))
        for item in pool:
            scoring.score(item, len(terms), task_type)
        pool.sort(key=lambda item: (item.status != "rejected", item.score, item.prior), reverse=True)

    # ── Entry point ─────────────────────────────────────────────────────────
    async def run(self, requirement, config: DiscoveryConfig | None = None,
                  http: httpx.AsyncClient | None = None, terms: list[ClassTerms] | None = None,
                  exclude: set[str] | None = None) -> DiscoveryResult:
        """``terms`` overrides the requirement's names (replanning); ``exclude`` skips known source keys."""
        config = config or DiscoveryConfig()
        data = requirement if isinstance(requirement, dict) else requirement.model_dump(mode="json")
        task_type = data.get("task_type", "object_detection")
        terms = terms or resolve_terms(requirement)
        exclude = exclude or set()
        result = DiscoveryResult(terms=terms, candidates=[])
        owned = http is None
        http = http or client()
        try:
            await self.emit("discovery.terms", "Tên lớp dùng để tìm: " + "; ".join(
                f"{t.name} → {t.en}" + (f" ({', '.join(t.synonyms)})" if t.synonyms else "") for t in terms),
                {"terms": [t.model_dump() for t in terms]})
            pool: list[SourceCandidate] = []
            if config.use_reference:
                reference = await self.adapters["coco"].match(terms, task_type)
                await self.emit("discovery.reference", f"{len(reference)} nguồn tham chiếu có sẵn nhãn khớp lớp.",
                                {"sources": [item.card() for item in reference]})
                await self._inspect(http, reference, terms, task_type)
                pool += reference
            if config.use_registries:
                found = [item for item in await self._registry_search(http, terms, task_type, config)
                         if item.key not in exclude]
                for item in found:
                    item.prior = self._prior(item, terms, task_type)
                chosen = []
                for platform in config.platforms:
                    ranked = sorted((item for item in found if item.platform == platform),
                                    key=lambda item: item.prior, reverse=True)
                    chosen += ranked[:config.inspect_top]
                    for item in ranked[config.inspect_top:]:
                        item.note("prior", f"Không kiểm tra (xếp hạng sơ bộ {item.prior}).")
                        pool.append(item)
                await self._inspect(http, chosen, terms, task_type)
                pool += chosen
            if config.use_web and task_type in ("object_detection", "classification"):
                web = [item for item in self.adapters["openverse"].candidates(terms) if item.key not in exclude]
                await self._inspect(http, web, terms, task_type)
                pool += web
            for item in pool:
                scoring.score(item, len(terms), task_type)
            if config.probe:
                await self.probe_stage(http, pool, terms, config, result, task_type)
            pool.sort(key=lambda item: (item.status != "rejected", item.score, item.prior), reverse=True)
            result.candidates = pool
            await self.emit("discovery.ranked", f"{len(result.ranked())} nguồn dùng được / {len(pool)} đã xét.",
                            {"top": [item.card() for item in result.ranked()[:10]]})
            return result
        finally:
            if owned:
                await http.aclose()
