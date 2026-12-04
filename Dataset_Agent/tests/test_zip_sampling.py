"""Check ZIP sampling with predictable upstream data."""
from io import BytesIO
from time import monotonic
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import httpx
from PIL import Image

from src.tools.remote_zip import ArchiveError, MIB, open_zip, read_member, zip_members
from src.tools.source_sample import get_sample


def sample_zip(filler=0, images=True):
    binary = BytesIO()
    photo = BytesIO()
    Image.new("RGB", (40, 30), (80, 110, 180)).save(photo, format="JPEG")
    with ZipFile(binary, "w") as archive:
        if filler:
            archive.writestr("model.pt", bytes(filler))
        archive.writestr("../not-a-sample.jpg", photo.getvalue())
        if images:
            archive.writestr("obj/data.yaml", "names: {7: motorcycle}\n")
            for number in range(3):
                archive.writestr(f"obj/train/images/{number}.jpg", photo.getvalue())
                archive.writestr(f"obj/train/labels/{number}.txt", "7 0.5 0.5 0.4 0.4\n")
    return binary.getvalue()


def fixture_http(archive, traffic=None, supports_range=True):
    def reply(request):
        path = request.url.path
        if path.startswith("/api/datasets/"):
            return httpx.Response(200, json={"siblings":[{"rfilename":"inner.zip"}]})
        if path.startswith("/v1/datasets/list/"):
            return httpx.Response(200, json={"datasetFiles":[{"name":"inner.zip"}]})
        if supports_range and "Range" in request.headers:
            start, stop = map(int, request.headers["Range"].removeprefix("bytes=").split("-"))
            chunk = archive[start:stop+1]
            if traffic is not None:
                traffic.append(len(chunk))
            return httpx.Response(206, headers={"Content-Range":f"bytes {start}-{stop}/{len(archive)}"},content=chunk)
        if traffic is not None:
            traffic.append(len(archive))
        return httpx.Response(200, content=archive)
    return httpx.MockTransport(reply)


class ArchiveSamplingTests(unittest.IsolatedAsyncioTestCase):
    async def sample(self, transport, platform, exclude=(), limit=2):
        async_client = httpx.AsyncClient(transport=transport)
        sync_client = httpx.Client(transport=transport)
        with patch("src.tools.source_sample.httpx.AsyncClient", return_value=async_client), \
             patch("src.tools.source_sample.httpx.Client", return_value=sync_client):
            return await get_sample(platform, "qa/source", exclude=exclude, limit=limit)

    async def test_zip_yolo_and_next_batch_on_both_platforms(self):
        for platform in ("huggingface", "kaggle"):
            with self.subTest(platform=platform):
                blob = sample_zip()
                first, detail = await self.sample(fixture_http(blob), platform)
                self.assertEqual(len(first),2)
                self.assertIn("ZIP", detail)
                self.assertTrue(all(item["boxes"][0]["label"] == "motorcycle" for item in first))
                names = {image["file"] for image in first}
                second, _ = await self.sample(fixture_http(blob), platform, exclude=names)
                self.assertEqual(len(second),1)
                self.assertNotIn(second[0]["file"],names)
                empty, message = await self.sample(fixture_http(blob), platform, exclude=names | {second[0]["file"]})
                self.assertEqual(empty,[])
                self.assertIn("Đã lấy hết ảnh",message)

    async def test_weights_only_zip_does_not_become_a_sample(self):
        images, detail = await self.sample(fixture_http(sample_zip(images=False, filler=16)), "huggingface")
        self.assertEqual(images, [])
        self.assertIn("không chứa tệp ảnh", detail)

    async def test_large_zip_uses_ranges(self):
        traffic = []
        archive = sample_zip(filler=34*MIB)
        images, _ = await self.sample(fixture_http(archive, traffic), "huggingface")
        self.assertEqual(len(images),2)
        self.assertLess(sum(traffic),2*MIB)

    async def test_bad_archive_produces_a_retryable_message(self):
        images, detail = await self.sample(fixture_http(b"corrupt ZIP"), "huggingface")
        self.assertEqual(images, [])
        self.assertIn("Chưa đọc được",detail)

    def test_member_limit_without_extracting_and_small_zip_without_ranges(self):
        fixture = fixture_http(sample_zip(filler=100), supports_range=False)
        with httpx.Client(transport=fixture) as client:
            with open_zip(client, "https://huggingface.co/test.zip", monotonic()+10) as archive:
                members = zip_members(archive)
                self.assertNotIn("../not-a-sample.jpg", members)
                with self.assertRaises(ArchiveError):
                    read_member(archive, members["model.pt"], 20)
