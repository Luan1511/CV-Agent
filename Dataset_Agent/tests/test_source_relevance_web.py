"""Exercise relevance screening in Chromium with reproducible upstream responses."""
from contextlib import ExitStack, closing
from io import BytesIO
import json
import os
from pathlib import Path
from urllib.parse import urljoin
import socket
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import httpx
from PIL import Image
from playwright.sync_api import expect, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".phase1-deps"))

import uvicorn
from src.api.phase1 import create_app
from src.models.discovery import DatasetSearchResult


def photo(name, color, *labels):
    data = BytesIO()
    Image.new("RGB", (320, 240), color).save(data, format="JPEG")
    return {"file": name + ".jpg", "data": data.getvalue(), "boxes": [
        {"label": label, "x": 0.25 + index * 0.5, "y": 0.5, "w": 0.3, "h": 0.5}
        for index, label in enumerate(labels)
    ]}


CAR = (210, 25, 25)
BIKE = (25, 210, 25)
UNKNOWN = (25, 25, 210)


class RelevanceWebTests(unittest.TestCase):
    def test_real_web_flow_for_four_source_scenarios(self):
        source_images = {
            "fixture/autos": [photo("car", CAR, "car"), photo("van", CAR, "vehicle")],
            "fixture/bikes": [photo("motorcycle", BIKE, "motorcycle")],
            "fixture/mixed": [
                photo("car-and-bike-labelled", BIKE, "car", "motorcycle"),
                photo("car-alone", CAR, "car"),
                photo("car-and-bike-unlabelled", BIKE, "car"),
                photo("collected-bike", BIKE, "xe máy"),
                photo("collected-car", CAR, "car"),
                photo("collected-no-bike", CAR, "vehicle"),
            ],
            "fixture/pets": [photo("pet-1", UNKNOWN), photo("pet-2", UNKNOWN, "ID 0")],
        }
        vision_calls = []
        warnings = []
        mode = {"sources": [], "type": "object_detection"}

        async def text_completion(system, user):
            if "dataset strategist" in system:
                return {"source_plans": [
                    {"source": "huggingface", "priority": 1, "search_queries": ["sample"]}
                ], "crawl_as_fallback": False}
            classification = mode["type"] == "classification"
            return {
                "task_type": mode["type"], "annotation_type": "class_label" if classification else "bbox",
                "classes": ["cat", "dog"] if classification else ["xe_may"],
                "target_images": 100, "search_keywords": ["cat", "dog"] if classification else ["motorcycle"],
                "suggested_sources": ["huggingface"],
            }

        async def search(client, source, query):
            return [DatasetSearchResult(dataset_id=name, platform=source, name=name,
                url="https://huggingface.co/datasets/" + name, search_query=query) for name in mode["sources"]]

        async def sample(platform, dataset_id, exclude=(), limit=5):
            candidates = [item for item in source_images[dataset_id] if item["file"] not in exclude]
            if dataset_id == "fixture/mixed":
                # Provide three previews, a mixed batch, then a batch without any matches.
                limit = min(limit, 3 if not exclude else 2)
            return (candidates[:limit], "Đã đọc ảnh mẫu.") if candidates else ([], "Đã lấy hết ảnh trực tiếp.")

        async def classify(prompt, jpeg):
            with Image.open(BytesIO(jpeg)) as image:
                pixel = image.getpixel((0, 0))
            vision_calls.append(pixel)
            if pixel[2] > 150:
                response = httpx.Response(429, request=httpx.Request("POST", "https://example.invalid"))
                raise httpx.HTTPStatusError("Rate limited", request=response.request, response=response)
            if pixel[1] > 150:
                assert "xe_may" in prompt
                return {"decision": "matched", "matched_classes": ["motorcycle"]}
            return {"decision": "rejected", "matched_classes": []}

        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            stack.enter_context(patch.dict("os.environ", {"NVIDIA_API_KEY": "browser-fixture"}))
            for target, fixture in (
                ("src.services.llm.nvidia_provider.NVIDIAProvider.complete_json", text_completion),
                ("src.services.llm.nvidia_provider.NVIDIAProvider.complete_image_json", classify),
                ("src.services.source_search.search_datasets", search),
                ("src.api.samples.get_sample", sample),
            ):
                stack.enter_context(patch(target, side_effect=fixture))
            self.db = Path(folder) / "screening.sqlite3"
            listener = socket.socket()
            listener.bind(("127.0.0.1", 0))
            server = uvicorn.Server(uvicorn.Config(create_app(self.db), log_level="error"))
            thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
            thread.start()
            try:
                for _ in range(100):
                    if server.started:
                        break
                    time.sleep(0.02)
                self.assertTrue(server.started)
                address = f"http://127.0.0.1:{listener.getsockname()[1]}"
                with sync_playwright() as pw:
                    browser = pw.chromium.launch(headless=True, executable_path=os.getenv("DATASET_E2E_CHROMIUM"))
                    try:
                        cases = (
                            ("car only", "object_detection", ["fixture/autos", "fixture/bikes"], self.car_only),
                            ("motorcycle with source label", "object_detection", ["fixture/bikes"], self.motorcycle_only),
                            ("mixed source and continued collection", "object_detection", ["fixture/mixed"], self.mixed_collection),
                            ("classification and NIM rate limit", "classification", ["fixture/pets"], self.manual_classification),
                        )
                        for name, kind, sources, check in cases:
                            with self.subTest(name=name):
                                mode.update(type=kind, sources=sources)
                                vision_calls.clear()
                                page = browser.new_page(viewport={"width": 390 if kind == "classification" else 1440, "height": 940})
                                page.on("pageerror", lambda error: warnings.append(str(error)))
                                page.route("https://fonts.googleapis.com/**", lambda route: route.abort())
                                try:
                                    self.create_and_find(page, address, len(sources), kind)
                                    check(page, vision_calls)
                                    print(f"Browser case passed: {name}", flush=True)
                                finally:
                                    page.close()
                        self.assertEqual(warnings, [])
                    finally:
                        browser.close()
            finally:
                server.should_exit = True
                thread.join(timeout=10)
                self.assertFalse(thread.is_alive())

    def create_and_find(self, page, address, candidates, kind):
        page.goto(address)
        page.get_by_role("button",name="Tạo dataset",exact=True).click()
        page.locator("#phase1-description").fill(
            "Phân loại 100 ảnh chó và mèo" if kind == "classification" else "Phát hiện xe máy với 100 ảnh"
        )
        page.get_by_role("button",name="Phân tích yêu cầu").click()
        expect(page.get_by_role("heading",name="Xác nhận yêu cầu")).to_be_visible()
        page.get_by_role("button",name="Xác nhận và lưu").click()
        page.get_by_role("button",name="Lập kế hoạch",exact=True).first.click()
        page.get_by_role("button",name="Xác nhận và lưu").click()
        page.get_by_role("button",name="Tiếp tục tìm nguồn").click()
        page.get_by_role("button",name="Bắt đầu tìm nguồn").click()
        expect(page.get_by_role("heading",name=f"Tìm được {candidates} dataset ứng viên")).to_be_visible()
        self.guide(page).get_by_role("button",name="Lấy ảnh mẫu từ nguồn gợi ý").click()
        expect(page.locator(".sample-group")).to_be_visible()
        expect(page.locator(".sample-group img").first).to_have_js_property("complete", True)
        self.assertGreater(page.locator(".sample-group img").first.evaluate("(img) => img.naturalWidth"), 0)

    def guide(self, page):
        return page.get_by_role("region", name="Tiến độ tìm nguồn")

    def saved_id(self, page):
        return page.evaluate("JSON.parse(localStorage.getItem('dataset-agent-demo-v1')).dataset.id")

    def shot(self, page, name):
        if directory := os.getenv("DATASET_QA_SCREENSHOTS"):
            page.screenshot(path=str(Path(directory) / (name + ".png")), full_page=True)

    def car_only(self, page, calls):
        group = page.locator(".sample-group")
        expect(group.get_by_text("0/2 ảnh đúng lớp")).to_be_visible()
        expect(group.locator("[data-relevance-status='rejected']")).to_have_count(2)
        expect(group.get_by_role("button", name="Thử nguồn khác")).to_be_visible()
        expect(group.get_by_role("button", name="Đưa", exact=False)).to_have_count(0)
        rid = self.saved_id(page)
        sid = group.get_attribute("id").removeprefix("sample-")
        result = page.request.put(urljoin(page.url, f"/api/requirements/{rid}/samples/{sid}"), data={"status": "accepted"})
        self.assertEqual(result.status, 422)
        self.assertEqual(len(calls), 2)
        self.shot(page, "01-only-cars")
        group.get_by_role("button", name="Thử nguồn khác").click()
        expect(self.guide(page).get_by_role("button", name="Lấy ảnh mẫu từ nguồn gợi ý")).to_be_focused()
        page.reload()
        expect(page.get_by_text("0/2 ảnh đúng lớp")).to_be_visible()

    def motorcycle_only(self, page, calls):
        expect(page.get_by_text("1/1 ảnh đúng lớp", exact=True)).to_be_visible()
        self.assertEqual(calls, [])
        page.get_by_role("button", name="Đưa 1 ảnh vào dataset").click()
        self.guide(page).get_by_role("link", name="Duyệt 1 ảnh chờ kiểm tra").click()
        image = page.locator("[data-review-image]")
        expect(image).to_have_count(1)
        expect(image.locator("[data-box-label]")).to_have_value("xe_may")
        image.get_by_role("button", name="Đã kiểm tra", exact=True).click()
        page.get_by_role("link", name="Xem báo cáo kiểm định").click()
        page.get_by_role("button", name="Đánh giá bbox đã duyệt").click()
        expect(page.get_by_text("Precision 100% · Recall 100%")).to_be_visible()
        self.shot(page, "02-motorcycle-audit")

    def mixed_collection(self, page, calls):
        group = page.locator(".sample-group")
        expect(group.get_by_text("2/3 ảnh đúng lớp")).to_be_visible()
        expect(group.locator("[data-relevance-status='rejected']")).to_have_count(1)
        group.get_by_role("button", name="Đưa 2 ảnh vào dataset").click()
        expect(group.get_by_text("2 đã đưa vào dataset", exact=False)).to_be_visible()
        group.get_by_role("button", name="Thu thập đến mục tiêu 100 ảnh").click()
        expect(page.get_by_text("Đợt vừa rồi không có ảnh đúng lớp để thêm", exact=False)).to_be_visible()
        expect(group.get_by_text("3/6 ảnh đúng lớp")).to_be_visible()
        expect(group.get_by_text("3 đã đưa vào dataset", exact=False)).to_be_visible()
        self.assertEqual(len(calls), 4)
        self.shot(page, "03-mixed-source")
        group.get_by_role("link", name="Duyệt ảnh đã chọn").click()
        images = page.locator("[data-review-image]")
        expect(images).to_have_count(3)
        expect(page.get_by_text("collected-car.jpg", exact=False)).to_have_count(0)
        labelled = images.filter(has_text="car-and-bike-labelled.jpg")
        expect(labelled.locator("[data-box-label]")).to_have_count(1)
        labelled.get_by_role("button", name="Đã kiểm tra", exact=True).click()
        page.reload()
        expect(page.locator("[data-review-image]")).to_have_count(3)
        expect(page.locator("[data-review-image]").filter(has_text="car-and-bike-labelled.jpg").locator("strong")).to_have_text("Đã kiểm tra")

    def manual_classification(self, page, calls):
        group = page.locator(".sample-group")
        expect(group.locator("[data-relevance-status='needs_review']")).to_have_count(2)
        expect(group.get_by_role("button", name="Đưa", exact=False)).to_have_count(0)
        # A legacy source with unreviewed samples already approved must still report zero admitted images.
        sid = group.get_attribute("id").removeprefix("sample-")
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("UPDATE sampled_sources SET status='accepted' WHERE id=?", (sid,))
            conn.execute("DELETE FROM sample_relevance WHERE iid IN (SELECT id FROM sample_images WHERE sid=?)", (sid,))
        page.reload()
        expect(group.get_by_text("0 đã đưa vào dataset", exact=False)).to_be_visible()
        group.get_by_role("button", name="Lọc lại ảnh cần duyệt").click()
        expect(group.get_by_text("NVIDIA NIM chưa kiểm tra được ảnh", exact=False)).to_have_count(2)
        expect(group.locator("[data-relevance-status='needs_review']")).to_have_count(2)
        first = group.locator("[data-sample-image]").filter(has_text="pet-1.jpg")
        first.get_by_role("combobox", name="Lớp có trong ảnh").select_option("dog")
        first.get_by_role("button", name="Xác nhận đúng lớp").click()
        second = group.locator("[data-sample-image]").filter(has_text="pet-2.jpg")
        second.get_by_role("button", name="Đánh dấu sai lớp").click()
        expect(group.get_by_text("1/2 ảnh đúng lớp")).to_be_visible()
        expect(group.get_by_text("1 đã đưa vào dataset", exact=False)).to_be_visible()
        self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), 390)
        self.shot(page, "04-manual-review-mobile")
        group.get_by_role("link", name="Duyệt ảnh đã chọn").click()
        expect(page.locator("[data-review-image]")).to_have_count(1)
        expect(page.get_by_role("combobox",name="Nhãn cấp ảnh")).to_have_value("dog")
        page.get_by_role("button", name="Đã kiểm tra", exact=True).click()
        expect(page.locator("[data-review-image] strong")).to_have_text("Đã kiểm tra")
