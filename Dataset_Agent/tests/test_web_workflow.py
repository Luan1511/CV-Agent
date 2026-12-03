"""Browser E2E for requirements -> confirmed plan -> source search and recovery.

Run with learning_env Python and an installed Playwright Chromium.
External NIM and dataset calls are fixtures; the UI, HTTP routes and SQLite are real.
"""
import asyncio
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".phase1-deps"))
import httpx
from playwright.sync_api import sync_playwright, expect
import uvicorn

from src.api.phase1 import create_app
from src.models.discovery import DatasetSearchResult


class WebWorkflowTests(unittest.TestCase):
    def test_user_can_advance_and_recover_after_search(self):
        mode = {"search": "found"}
        requirement = {
            "task_type": "object_detection", "annotation_type": "bbox", "classes": ["motorbike"],
            "target_images": 100, "search_keywords_by_language": {"en": ["motorbike"], "vi": ["xe m\u00e1y"]},
            "suggested_sources": ["huggingface", "roboflow"],
            "description": "100 images of motorbikes for object detection.",
        }
        async def completion(system, user):
            await asyncio.sleep(0.15)
            if "dataset strategist" in system:
                return {
                    "source_plans": [
                        {"source": "huggingface", "priority": 1, "search_queries": ["motorbike", "scooter"]},
                        {"source": "roboflow", "priority": 2, "search_queries": ["motorbike"]},
                    ],
                    "crawl_as_fallback": False,
                }
            return requirement

        async def search(client, source, query):
            await asyncio.sleep(0.8)
            if mode["search"] == "failed":
                raise httpx.ConnectError("Fixture upstream is unavailable.")
            if mode["search"] == "empty":
                return []
            return [DatasetSearchResult(
                dataset_id="fixture/motorbike", platform=source, name="Motorbike images",
                description="Fixture metadata for browser verification.", license="CC0",
                url="https://huggingface.co/datasets/fixture/motorbike", search_query=query,
            )]

        errors = []
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            stack.enter_context(patch("src.services.llm.nvidia_provider.NVIDIAProvider.complete_json", side_effect=completion))
            stack.enter_context(patch("src.services.source_search.search_datasets", side_effect=search))
            # Instantiation still verifies that credentials are configured.
            stack.enter_context(patch.dict("os.environ", {"NVIDIA_API_KEY": "browser-fixture"}))
            from io import BytesIO
            from PIL import Image
            image = BytesIO()
            Image.new("RGB", (16, 16)).save(image, format="JPEG")
            batches = []
            async def sample(platform, dataset_id, exclude=(), limit=5):
                count = limit if exclude else 1
                if exclude:
                    batches.append(count)
                return [{"file": f"bike-{len(exclude)+i}.jpg", "data": image.getvalue(),
                         "boxes": [{"label":"motorbike","x":.5,"y":.5,"w":.5,"h":.5}]}
                        for i in range(count)], "Ảnh motorbike"
            stack.enter_context(patch("src.api.samples.get_sample", side_effect=sample))
            app = create_app(Path(folder) / "browser.sqlite3")
            listener = socket.socket()
            listener.bind(("127.0.0.1", 0))
            server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
            thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
            thread.start()
            try:
                for _ in range(100):
                    if server.started:
                        break
                    time.sleep(0.02)
                self.assertTrue(server.started)
                base = f"http://127.0.0.1:{listener.getsockname()[1]}"
                with sync_playwright() as pw:
                    browser = pw.chromium.launch(headless=True, executable_path=os.getenv("DATASET_E2E_CHROMIUM"))
                    try:
                        page = browser.new_page(viewport={"width": 1440, "height": 1000}, accept_downloads=True)
                        page.on("pageerror", lambda error: errors.append(str(error)))
                        page.route("https://fonts.googleapis.com/**", lambda route: route.abort())
                        page.goto(base)
                        page.get_by_role("button", name="Tạo dataset", exact=True).click()
                        page.locator("#phase1-description").fill("Create 100 motorbike images for object detection")
                        page.get_by_role("button", name="Phân tích yêu cầu", exact=True).click()
                        expect(page.get_by_role("heading", name="Xác nhận yêu cầu")).to_be_visible()
                        page.get_by_role("button", name="Xác nhận và lưu", exact=True).click()
                        expect(page.get_by_role("heading", name="Lập kế hoạch thu thập", exact=True)).to_be_visible()
                        page.get_by_role("button", name="Lập kế hoạch", exact=True).first.click()
                        expect(page.get_by_role("button", name="Xác nhận và lưu", exact=True)).to_be_visible()
                        page.get_by_role("button", name="Xác nhận và lưu", exact=True).click()
                        expect(page.get_by_role("button", name="Tiếp tục tìm nguồn", exact=True)).to_be_visible()
                        page.get_by_role("button", name="Tiếp tục tìm nguồn", exact=True).click()
                        expect(page.get_by_role("button", name="Bắt đầu tìm nguồn", exact=True)).to_be_enabled()

                        page.get_by_role("button", name="Bắt đầu tìm nguồn", exact=True).click()
                        expect(page.get_by_role("heading", name="Đang tìm nguồn", exact=True)).to_be_visible()
                        page.get_by_role("link", name="Về Tổng quan", exact=True).click()
                        expect(page.get_by_role("link", name="Xem tiến độ tìm nguồn", exact=True)).to_be_visible()
                        page.reload()
                        page.get_by_role("link", name="Xem tiến độ tìm nguồn", exact=True).click()
                        expect(page.get_by_role("heading", name="Tìm được 1 dataset ứng viên", exact=True)).to_be_visible(timeout=15000)
                        expect(page.get_by_role("link", name="Mở dataset ↗", exact=True)).to_have_count(1)
                        expect(page.get_by_text("Tra cứu trên trang nguồn", exact=True)).to_be_visible()
                        self.assertTrue(page.locator(".source-query").count())
                        with page.expect_download() as download:
                            page.get_by_role("button", name="Tải danh sách nguồn", exact=True).click()
                        exported = json.loads(Path(download.value.path()).read_text(encoding="utf-8"))
                        self.assertEqual(exported["status"], "completed")
                        self.assertEqual(len(exported["sources"][0]["results"]), 1)
                        page.reload()
                        expect(page.get_by_role("heading", name="Tìm được 1 dataset ứng viên", exact=True)).to_be_visible()
                        # Only write screenshots when explicitly requested by the runner.
                        screenshot_dir = os.getenv("DATASET_E2E_SCREENSHOTS")
                        if screenshot_dir:
                            page.screenshot(path=str(Path(screenshot_dir) / "sources-desktop.png"), full_page=True)
                        page.set_viewport_size({"width": 390, "height": 844})
                        self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), 390)
                        expect(page.get_by_role("button", name="Tìm lại nguồn", exact=True)).to_be_visible()
                        if screenshot_dir:
                            page.screenshot(path=str(Path(screenshot_dir) / "sources-mobile.png"), full_page=True)
                        page.set_viewport_size({"width": 1440, "height": 1000})

                        mode["search"] = "empty"
                        page.get_by_role("button", name="Tìm lại nguồn", exact=True).click()
                        expect(page.get_by_role("heading", name="Chưa tìm thấy dataset phù hợp", exact=True)).to_be_visible(timeout=15000)
                        expect(page.get_by_role("button", name="Xem kế hoạch", exact=True)).to_be_visible()
                        mode["search"] = "failed"
                        page.get_by_role("button", name="Tìm lại nguồn", exact=True).click()
                        expect(page.get_by_role("heading", name="Chưa tìm nguồn thành công", exact=True)).to_be_visible(timeout=15000)
                        mode["search"] = "found"
                        page.get_by_role("button", name="Tìm lại nguồn", exact=True).click()
                        expect(page.get_by_role("heading", name="Tìm được 1 dataset ứng viên", exact=True)).to_be_visible(timeout=15000)

                        page.route("**/api/phase3/**", lambda route: route.fulfill(
                            status=503, content_type="application/json", body='{"detail":"Fixture connection failure"}'))
                        page.reload()
                        expect(page.get_by_role("alert")).to_have_text("Fixture connection failure")
                        page.unroute("**/api/phase3/**")
                        page.get_by_role("button", name="Tải lại trạng thái", exact=True).click()
                        expect(page.get_by_role("heading", name="Tìm được 1 dataset ứng viên", exact=True)).to_be_visible()
                        guide = page.get_by_role("region", name="Tiến độ tìm nguồn")
                        page.route("**/samples", lambda route: route.fulfill(status=502, json={"detail":"Lỗi tải mẫu"}) if route.request.method=="POST" else route.continue_())
                        guide.get_by_role("button", name="Lấy ảnh mẫu từ nguồn gợi ý").click()
                        expect(page.get_by_role("alert")).to_contain_text("Lỗi tải mẫu")
                        page.unroute("**/samples")
                        page.get_by_role("button", name="Thử lại thao tác vừa lỗi").click()
                        guide.get_by_role("button", name="Xem 1 ảnh mẫu").click()
                        page.get_by_role("button", name="Đưa 1 ảnh vào dataset").click()
                        guide.get_by_role("link", name="Duyệt 1 ảnh chờ kiểm tra").click()
                        page.get_by_role("button", name="Đến ảnh chờ duyệt").click()
                        expect(page.locator("[data-review-image]")).to_be_focused()
                        page.get_by_role("button", name="Cần sửa nhãn", exact=True).click()
                        page.reload()
                        page.get_by_role("button", name="Mở ảnh cần sửa").click()
                        expect(page.locator("[data-review-image]")).to_be_focused()
                        page.get_by_role("button", name="Đã kiểm tra", exact=True).click()
                        expect(page.locator("[data-review-image] strong").filter(has_text="Đã kiểm tra")).to_be_visible()
                        page.get_by_role("link", name="Thu thập tiếp · còn thiếu 99 ảnh").click()
                        expect(page.get_by_role("button", name="Thu thập đến mục tiêu 100 ảnh").first).to_be_visible()
                        page.locator('[data-nav="overview"]').click()
                        expect(page.get_by_role("link", name="Thu thập tiếp · còn thiếu 99 ảnh")).to_be_visible()
                        page.get_by_role("link", name="Xem báo cáo kiểm định").click()
                        page.get_by_role("button", name="Đánh giá bbox đã duyệt").click()
                        expect(page.get_by_text("Precision 100% · Recall 100%")).to_be_visible()
                        page.reload()
                        expect(page.get_by_text("Precision 100% · Recall 100%")).to_be_visible()
                        page.locator('[data-nav="sources"]').click()
                        guide.get_by_role("button", name="Thu thập đến mục tiêu 100 ảnh").click()
                        expect(guide.get_by_role("link", name="Duyệt 99 ảnh chờ kiểm tra")).to_be_visible(timeout=30000)
                        self.assertEqual(batches, [5]*19 + [4])
                        page.reload()
                        expect(guide.get_by_role("link", name="Duyệt 99 ảnh chờ kiểm tra")).to_be_visible()
                        self.assertEqual(errors, [])
                    finally:
                        browser.close()
            finally:
                server.should_exit = True
                thread.join(timeout=10)
                self.assertFalse(thread.is_alive())


if __name__ == "__main__":
    unittest.main()
