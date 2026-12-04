"""Ten browser checks for edge cases and the exported annotation reports."""
import asyncio
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import socket
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

from tests.test_source_relevance_web import BIKE, UNKNOWN, photo

import httpx
from playwright.sync_api import expect, sync_playwright
import uvicorn
from src.api.phase1 import create_app
from src.api.samples import prepare
from src.models.discovery import DatasetSearchResult


class AdditionalWebTests(unittest.TestCase):
    def test_ten_cases(self):
        async def search(client, source, query):
            names = ["qa/source", "qa/alternative"] if self.case == "archive" else ["qa/source"]
            return [DatasetSearchResult(dataset_id=n, platform=source, name=n,
                    url="https://huggingface.co/datasets/"+n, search_query=query) for n in names]

        async def sample(platform, dataset_id, exclude=(), limit=5):
            self.calls += 1
            if self.case == "retry" and self.calls == 1:
                raise httpx.ConnectError("test failure")
            if self.case == "archive" and dataset_id == "qa/source" and self.calls == 1:
                return [], "Chưa thấy tệp ảnh trực tiếp. Định dạng tìm thấy: .zip"
            if self.case == "alternate":
                return [photo("unknown", UNKNOWN)], "Ảnh thiếu nhãn"
            if self.case == "quota":
                return [photo(f"bike-{i}", BIKE, "motorcycle") for i in range(3)], "Ba ảnh đạt"
            if self.case == "duplicate":
                await asyncio.sleep(.15)
            if self.case == "audit":
                return [photo("duplicate-box", BIKE, "motorcycle", "motorcycle")], "Hai bbox"
            return [photo("bike", BIKE, "motorcycle")], "Ảnh xe máy"

        async def classify(prompt, image):
            self.vision_count += 1
            if self.vision_count == 1:
                return {"decision": "matched", "matched_classes": ["vehicle"]}
            return {"decision": "matched", "matched_classes": ["motorcycle"]}

        checks = [
            ("archive", self.archive),
            ("retry", self.retry),
            ("alternate", self.malformed_model),
            ("duplicate", self.duplicate_submission),
            ("switch", self.switch),
            ("quota", self.quota),
            ("bbox", self.invalid_bbox),
            ("audit", self.audit_file),
            ("stale", self.stale_audit),
            ("inspection", self.inspection_file),
        ]
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            self.db = Path(folder) / "qa.sqlite3"
            stack.enter_context(patch.dict("os.environ", {"NVIDIA_API_KEY": "browser-fixture"}))
            for name, fixture in (
                ("src.services.source_search.search_datasets", search),
                ("src.api.samples.get_sample", sample),
                ("src.services.llm.nvidia_provider.NVIDIAProvider.complete_image_json", classify),
            ):
                stack.enter_context(patch(name, side_effect=fixture))
            listener = socket.socket()
            listener.bind(("127.0.0.1", 0))
            self.base = f"http://127.0.0.1:{listener.getsockname()[1]}"
            server = uvicorn.Server(uvicorn.Config(create_app(self.db), log_level="error"))
            thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
            thread.start()
            try:
                for _ in range(100):
                    if server.started:
                        break
                    time.sleep(.02)
                self.assertTrue(server.started)
                with sync_playwright() as pw:
                    browser = pw.chromium.launch(headless=True, executable_path=os.getenv("DATASET_E2E_CHROMIUM"))
                    try:
                        for name, check in checks:
                            with self.subTest(name=name):
                                self.case = name
                                self.calls = self.vision_count = 0
                                self.page = browser.new_page(base_url=self.base, accept_downloads=True)
                                errors = []
                                self.page.on("pageerror", lambda error: errors.append(str(error)))
                                self.page.route("https://fonts.googleapis.com/**", lambda route: route.abort())
                                try:
                                    check()
                                    self.assertEqual(errors, [])
                                    print(f"PASS {name}", flush=True)
                                finally:
                                    self.page.close()
                    finally:
                        browser.close()
            finally:
                server.should_exit = True
                thread.join(timeout=10)
                self.assertFalse(thread.is_alive())

    def seed(self, name):
        req = self.page.request.post("/api/phase1/requirements", data={
            "name": name, "user_request": "Find 100 motorbike photos", "output_format": "COCO",
            "requirement": {"task_type": "object_detection", "annotation_type": "bbox",
                            "classes": ["xe_may"], "target_images": 100},
        })
        self.assertEqual(req.status, 201)
        rid = req.json()["id"]
        plan = self.page.request.put(f"/api/phase2/requirements/{rid}/plan", data={
            "source_plans": [{"source": "huggingface", "priority": 1, "search_queries": ["motorbike"]}],
            "target_images": 100, "crawl_as_fallback": False,
            "validation_strategy": "siglip", "labeling_strategy": "grounding_dino",
        })
        self.assertEqual(plan.status, 200)
        return rid

    def find(self, rid=None):
        page = self.page
        rid = rid or self.seed(f"QA {self.case}")
        page.goto("/")
        page.locator("#dataset-switch").select_option(rid)
        expect(page.locator("#dataset-name")).to_contain_text("QA")
        page.locator('[data-nav="sources"]').click()
        page.get_by_role("button",name="Bắt đầu tìm nguồn",exact=True).click()
        expect(page.get_by_role("heading", name="Tìm được", exact=False)).to_be_visible()
        return rid

    def take(self):
        self.page.get_by_role("button", name="Lấy ảnh mẫu từ nguồn gợi ý").click()
        return self.page.locator(".sample-group")

    def accept_and_review(self):
        self.find()
        group = self.take()
        group.get_by_role("button", name="Đưa 1 ảnh vào dataset").click()
        group.get_by_role("link", name="Duyệt ảnh đã chọn").click()
        image = self.page.locator("[data-review-image]")
        expect(image).to_be_visible()
        return image

    def verify(self, image):
        image.get_by_role("button", name="Đã kiểm tra", exact=True).click()
        expect(image.locator("strong")).to_have_text("Đã kiểm tra")

    def audit(self):
        self.page.locator('[data-nav="experiments"]').click()
        self.page.get_by_role("button", name="Đánh giá bbox đã duyệt").click()
        expect(self.page.get_by_text("Precision", exact=False)).to_be_visible()

    def download(self, label, filename):
        with self.page.expect_download() as item:
            self.page.get_by_role("button",name=label).click()
        self.assertEqual(item.value.suggested_filename, filename)
        text = Path(item.value.path()).read_text(encoding="utf-8")
        result = json.loads(text)
        if directory := os.getenv("DATASET_EXTRA_QA_ARTIFACTS"):
            (Path(directory) / filename).write_text(text, encoding="utf-8")
        return result

    def archive(self):
        self.find()
        group = self.take()
        expect(group.get_by_text("Định dạng tìm thấy: .zip", exact=False)).to_be_visible()
        self.assertEqual(group.get_by_role("button", name="Đưa",exact=False).count(),0)
        group.get_by_role("button",name="Thử nguồn khác").click()
        next_source = self.page.get_by_role("button",name="Lấy ảnh mẫu từ nguồn gợi ý")
        expect(next_source).to_be_focused()
        next_source.click()
        expect(self.page.get_by_role("button", name="Đưa 1 ảnh vào dataset")).to_be_visible()
        original = self.page.locator(".sample-group").filter(
            has=self.page.get_by_role("heading", name="qa/source", exact=True))
        original.get_by_role("button", name="Lấy lại mẫu").click()
        expect(original.get_by_text("1/1 ảnh đúng lớp", exact=True)).to_be_visible()
        expect(self.page.locator(".sample-group")).to_have_count(2)

    def retry(self):
        self.find()
        self.take()
        expect(self.page.get_by_role("alert")).to_contain_text("Không lấy được mẫu")
        self.page.get_by_role("button",name="Thử lại thao tác vừa lỗi").click()
        expect(self.page.locator(".sample-group")).to_have_count(1)
        expect(self.page.get_by_text("1/1 ảnh đúng lớp",exact=True)).to_be_visible()

    def malformed_model(self):
        self.find()
        group = self.take()
        expect(group.get_by_text("0/1 ảnh đúng lớp")).to_be_visible()
        expect(group.get_by_text("Cần duyệt chủ đề",exact=True)).to_be_visible()
        group.get_by_role("button",name="Lọc lại ảnh cần duyệt").click()
        expect(group.get_by_role("button",name="Đưa 1 ảnh vào dataset")).to_be_visible()

    def duplicate_submission(self):
        rid = self.find()
        result = self.page.evaluate("""async path => {
            const data = {platform:'huggingface',dataset_id:'qa/source'};
            const send = () => fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
            return Promise.all([send(),send()]).then(r=>Promise.all(r.map(x=>x.json())));
        }""", f"/api/requirements/{rid}/samples")
        self.assertEqual(result[0],result[1])
        self.page.reload()
        expect(self.page.locator(".sample-group")).to_have_count(1)
        expect(self.page.locator("[data-sample-image]")).to_have_count(1)

    def switch(self):
        first, second = self.seed("QA slow"), self.seed("QA latest")
        page = self.page
        page.goto("/")
        switcher = page.locator("#dataset-switch")
        expect(switcher.locator(f'option[value="{first}"]')).to_have_count(1)
        delayed = []
        page.route(f"**/api/phase1/requirements/{first}", lambda route: delayed.append(route))
        switcher.select_option(first)
        expect(switcher).to_have_value(first)
        switcher.select_option(second)
        expect(page.locator("#dataset-name")).to_have_text("QA latest")
        self.assertEqual(len(delayed), 1)
        with page.expect_event("requestfinished", predicate=lambda request: request.url.endswith("/"+first)):
            delayed[0].continue_()
        page.evaluate("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
        expect(page.locator("#dataset-name")).to_have_text("QA latest")

    def quota(self):
        rid = self.seed("QA quota")
        with closing(sqlite3.connect(self.db)) as conn, conn:
            prepare(conn)
            sid = str(uuid4())
            conn.execute("INSERT INTO sampled_sources(id,rid,platform,dataset,run,info,status) VALUES (?,?,?,?,?,?,?)",
                         (sid,rid,"huggingface","qa/prior","run","99 ảnh","accepted"))
            conn.executemany("INSERT INTO sample_images(id,sid,file,boxes,data,review) VALUES (?,?,?,?,?,?)",
                [(str(uuid4()),sid,f"prior-{i}.jpg","[]",b"legacy","verified") for i in range(99)])
        self.find(rid)
        self.take()
        group = self.page.locator(".sample-group").filter(has=self.page.get_by_role("heading",name="qa/source",exact=True))
        group.get_by_role("button",name="Đưa 1 ảnh vào dataset").click()
        expect(group.get_by_text("1 đã đưa vào dataset",exact=False)).to_be_visible()
        self.page.locator('[data-nav="overview"]').click()
        expect(self.page.get_by_text("100 / 100",exact=True)).to_be_visible()

    def invalid_bbox(self):
        image = self.accept_and_review()
        image.get_by_text("Kiểm tra lớp và chỉnh bbox").click()
        image.locator('[data-coord="x"]').fill("3")
        image.get_by_role("button",name="Đã kiểm tra",exact=True).click()
        expect(self.page.get_by_role("alert")).to_contain_text("Khung phải nằm trong ảnh")
        expect(image.locator("strong")).to_have_text("Chờ duyệt")
        expect(image.locator('[data-coord="x"]')).to_have_value("3")
        rid = self.page.evaluate("JSON.parse(localStorage.getItem('dataset-agent-demo-v1')).dataset.id")
        iid = image.get_attribute("id").removeprefix("review-")
        invalid = self.page.request.put(f"/api/requirements/{rid}/samples/images/{iid}", data={
            "status":"verified", "boxes":[{"label":"xe_may","x":.03,"y":.5,"w":.3,"h":.5}],
        })
        self.assertEqual(invalid.status, 422)

    def audit_file(self):
        image = self.accept_and_review()
        image.get_by_text("Kiểm tra lớp và chỉnh bbox").click()
        image.get_by_role("button",name="Bỏ khung").last.click()
        self.verify(image)
        self.audit()
        data = self.download("Xuất kết quả và dữ liệu đối chiếu","doi-chieu-bbox.json")
        self.assertEqual((data["source_count"],data["reference_count"],data["matched"]), (2,1,1))
        self.assertEqual((data["precision"],data["recall"]),(0.5,1))
        self.assertTrue(data["is_current"])
        self.assertEqual(data["images"][0]["reference_boxes"][0]["label"],"xe_may")

    def stale_audit(self):
        image = self.accept_and_review()
        self.verify(image)
        self.audit()
        self.page.locator('[data-nav="review"]').click()
        image.get_by_role("button",name="Sai chủ đề").click()
        expect(self.page.get_by_role("heading",name="Chưa có ảnh được chọn")).to_be_visible()
        self.page.locator('[data-nav="experiments"]').click()
        expect(self.page.get_by_text("Báo cáo cũ",exact=False)).to_be_visible()
        self.page.reload()
        expect(self.page.get_by_text("Báo cáo cũ",exact=False)).to_be_visible()
        expect(self.page.locator("[data-audit-export]")).to_have_count(0)

    def inspection_file(self):
        image = self.accept_and_review()
        self.verify(image)
        self.page.locator('[data-nav="experiments"]').click()
        data = self.download("Xuất báo cáo kiểm định ảnh","kiem-dinh-anh.json")
        self.assertEqual(data["requirement"]["output_format"], "COCO")
        images = [i for g in data["sources"] for i in g["images"] if i["included"]]
        self.assertEqual(len(images),1)
        self.assertEqual(images[0]["edited"]["boxes"][0]["label"],"xe_may")
        self.assertNotIn("annotations",data)
        self.assertNotIn("categories",data)
