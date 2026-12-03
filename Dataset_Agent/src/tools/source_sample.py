"""Inspect a small sample of directly accessible images and YOLO annotations."""
import asyncio
from io import BytesIO
from pathlib import PurePosixPath
from urllib.parse import quote

import httpx
import yaml
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
LIMIT = 12 * 1024 * 1024


async def read_file(client, url, limit):
    data = bytearray()
    async with client.stream("GET", url) as reply:
        reply.raise_for_status()
        async for chunk in reply.aiter_bytes():
            data.extend(chunk)
            if len(data) > limit:
                raise ValueError("Tệp vượt giới hạn lấy mẫu.")
    return bytes(data)


def read_class_names(data: bytes, filename: str) -> dict[int, str]:
    content = data.decode("utf-8-sig")
    if PurePosixPath(filename).suffix.lower() in {".yaml", ".yml"}:
        document = yaml.safe_load(content)
        names = document.get("names") if isinstance(document, dict) else None
    else:
        names = content.splitlines()
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict):
        return {}
    return {int(key): value.strip() for key, value in names.items()
            if isinstance(key, (int, str)) and str(key).isascii() and str(key).isdecimal()
            and len(str(key)) <= 8 and isinstance(value, str) and value.strip()}


def read_boxes(data, names):
    boxes = []
    for line in data.decode("utf-8-sig").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            label = int(parts[0])
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            continue
        if label >= 0 and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1:
            boxes.append({"label": names.get(label, f"ID {label}"),
                          "x": x, "y": y, "w": w, "h": h})
    return boxes


async def get_sample(platform, dataset_id, exclude=(), limit=5):
    slug = quote(dataset_id, safe="/")
    async with httpx.AsyncClient(timeout=18, follow_redirects=True) as client:
        if platform == "kaggle":
            root = f"https://api.kaggle.com/v1/datasets"
            listing = await client.get(f"{root}/list/{slug}", params={"pageSize": 500})
            listing.raise_for_status()
            files = {item["name"] for item in listing.json()["datasetFiles"]}
            def url(name):
                return f"{root}/download/{slug}/" + quote(name, safe="")
        else:
            root = f"https://huggingface.co/datasets/{slug}/resolve/main/"
            listing = await client.get(f"https://huggingface.co/api/datasets/{slug}")
            listing.raise_for_status()
            files = {item["rfilename"] for item in listing.json().get("siblings", [])}
            def url(name):
                return root + quote(name, safe="/")

        def annotation(name):
            txt = str(PurePosixPath(name).with_suffix(".txt"))
            alternative = "/".join("labels" if part == "images" else part for part in txt.split("/"))
            return next((candidate for candidate in (alternative, txt) if candidate in files), None)

        images = sorted((name for name in files if PurePosixPath(name).suffix.lower() in IMAGE_EXTENSIONS),
                        key=lambda name: (annotation(name) is None, name))
        if not images:
            kinds = sorted({PurePosixPath(name).suffix.lower() for name in files} - {""})
            return [], "Chưa thấy tệp ảnh trực tiếp trong danh sách đã kiểm tra. Định dạng tìm thấy: " + ", ".join(kinds[:8])
        names = {}
        mappings = [name for name in sorted(files) if name.endswith(".names")
                    or PurePosixPath(name).name in {"classes.txt", "data.yaml", "dataset.yaml", "data.yml", "dataset.yml"}]
        for mapping in mappings:
            try:
                names = read_class_names(await read_file(client, url(mapping), 65536), mapping)
                if names:
                    break
            except (ValueError, httpx.HTTPError, yaml.YAMLError, RecursionError):
                continue

        async def one(name):
            data = await read_file(client, url(name), LIMIT)
            with Image.open(BytesIO(data)) as image:
                if image.width * image.height > 24_000_000:
                    raise ValueError("Ảnh quá lớn.")
                image.load()
                output = BytesIO()
                image.convert("RGB").save(output, format="JPEG", quality=88)
            boxes = []
            label_file = annotation(name)
            if label_file:
                try:
                    boxes = read_boxes(await read_file(client, url(label_file), 512000), names)
                except (ValueError, httpx.HTTPError):
                    pass
            return {"file": name, "boxes": boxes, "data": output.getvalue()}

        remaining = [name for name in images if name not in exclude][:limit]
        if not remaining:
            return [], "Đã lấy hết ảnh trực tiếp trong danh sách tệp đã kiểm tra."
        results = await asyncio.gather(*(one(n) for n in remaining), return_exceptions=True)
        good = [r for r in results if isinstance(r, dict)]
        if not good:
            raise ValueError("Không đọc được ảnh mẫu từ nguồn. Hãy thử lại hoặc chọn nguồn khác.")
        return good, f"Đã đọc {len(good)}/{len(remaining)} ảnh mẫu."

