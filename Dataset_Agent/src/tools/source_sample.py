"""Take samples from loose images or ZIP archives with YOLO labels."""
import asyncio
import itertools
from time import monotonic
from zipfile import BadZipFile
import zlib
from io import BytesIO
from pathlib import PurePosixPath
from urllib.parse import quote

import httpx
import yaml
from PIL import Image

from src.tools.remote_zip import open_zip, read_member, time_left, zip_members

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


def annotation_file(name, files):
    direct = str(PurePosixPath(name).with_suffix(".txt"))
    sibling = "/".join("labels" if part == "images" else part for part in direct.split("/"))
    return next((candidate for candidate in (sibling, direct) if candidate in files), None)


def image_files(files):
    return sorted((name for name in files if PurePosixPath(name).suffix.lower() in IMAGE_EXTENSIONS),
                  key=lambda name: (annotation_file(name, files) is None, name))


def class_mapping_files(files):
    return sorted(name for name in files if name.endswith(".names")
                  or PurePosixPath(name).name in {"classes.txt", "data.yaml", "dataset.yaml", "data.yml", "dataset.yml"})


def decode_photo(data):
    try:
        with Image.open(BytesIO(data)) as image:
            if image.width * image.height > 24_000_000:
                raise ValueError("Ảnh quá lớn.")
            image.load()
            output = BytesIO()
            image.convert("RGB").save(output, format="JPEG", quality=88)
        return output.getvalue()
    except Image.DecompressionBombError as exc:
        raise ValueError("Ảnh quá lớn.") from exc


async def sample_direct(client, url, files, remaining):
    if not remaining:
        return []
    names = {}
    for mapping in class_mapping_files(files):
        try:
            names = read_class_names(await read_file(client, url(mapping), 65536), mapping)
            if names:
                break
        except (ValueError, httpx.HTTPError, yaml.YAMLError, RecursionError):
            continue

    async def one(name):
        photo = decode_photo(await read_file(client, url(name), LIMIT))
        boxes = []
        label_file = annotation_file(name, files)
        if label_file:
            try:
                boxes = read_boxes(await read_file(client, url(label_file), 512000), names)
            except (ValueError, httpx.HTTPError):
                pass
        return {"file": name, "boxes": boxes, "data": photo}

    results = await asyncio.gather(*(one(name) for name in remaining), return_exceptions=True)
    return [result for result in results if isinstance(result, dict)]


def sample_archives(archives, exclude, limit, deadline):
    found = []
    saw_images = False
    unreadable = False
    with httpx.Client(timeout=12, follow_redirects=True) as client:
        for filename, address in archives:
            if len(found) >= limit:
                break
            try:
                with open_zip(client, address, deadline) as archive:
                    members = zip_members(archive)
                    images = image_files(members)
                    saw_images |= bool(images)
                    mapping_by_dir = {}
                    for name in class_mapping_files(members):
                        mapping_by_dir.setdefault(PurePosixPath(name).parent, []).append(name)
                    loaded_mappings = {}
                    remaining = (name for name in images if f"{filename}::{name}" not in exclude)
                    for name in itertools.islice(remaining, (limit-len(found))*3):
                        time_left(deadline)
                        try:
                            data = decode_photo(read_member(archive, members[name], LIMIT))
                        except (OSError, ValueError, BadZipFile, RuntimeError, zlib.error):
                            unreadable = True
                            continue
                        boxes = []
                        label = annotation_file(name, members)
                        if label:
                            names = archive_class_names(archive, name, members, mapping_by_dir, loaded_mappings)
                            try:
                                boxes = read_boxes(read_member(archive, members[label], 512000), names)
                            except (OSError, ValueError, BadZipFile, RuntimeError, zlib.error):
                                pass
                        found.append({"file": f"{filename}::{name}", "boxes": boxes, "data": data})
                        if len(found) == limit:
                            break
            except (httpx.HTTPError, OSError, ValueError, BadZipFile, RuntimeError, zlib.error):
                unreadable = True
                if monotonic() >= deadline:
                    break
    if found:
        return found, f"Đã đọc {len(found)} ảnh từ ZIP."
    if unreadable:
        return [], "Chưa đọc được ảnh trong ZIP. Kiểm tra quyền tải, dung lượng hoặc thử nguồn khác."
    if saw_images:
        return [], "Đã lấy hết ảnh trong tệp trực tiếp và ZIP đã kiểm tra."
    return [], "ZIP đã kiểm tra không chứa tệp ảnh. Hãy thử nguồn dữ liệu khác."


def archive_class_names(archive, image, members, mapping_by_dir, loaded):
    for folder in PurePosixPath(image).parents:
        for name in mapping_by_dir.get(folder, ()):
            if name not in loaded:
                try:
                    loaded[name] = read_class_names(read_member(archive, members[name], 65536), name)
                except (ValueError, OSError, BadZipFile, RuntimeError, zlib.error, yaml.YAMLError):
                    loaded[name] = {}
            if loaded[name]:
                return loaded[name]
    return {}


async def get_sample(platform, dataset_id, exclude=(), limit=5):
    slug = quote(dataset_id, safe="/")
    excluded = set(exclude)
    deadline = monotonic() + 58
    async with httpx.AsyncClient(timeout=18, follow_redirects=True) as client:
        if platform == "kaggle":
            root = "https://api.kaggle.com/v1/datasets"
            listing = await client.get(f"{root}/list/{slug}", params={"pageSize": 500})
            listing.raise_for_status()
            files = {item["name"] for item in listing.json()["datasetFiles"]}
            def url(name):
                return f"{root}/download/{slug}/" + quote(name, safe="")
        else:
            root = f"https://huggingface.co/datasets/{slug}"
            listing = await client.get(f"https://huggingface.co/api/datasets/{slug}")
            listing.raise_for_status()
            metadata = listing.json()
            files = {item["rfilename"] for item in metadata.get("siblings", [])}
            revision = quote(metadata.get("sha") or "main", safe="")
            def url(name):
                return f"{root}/resolve/{revision}/" + quote(name, safe="/")

        loose = image_files(files)
        remaining = [name for name in loose if name not in excluded][:limit]
        direct = await sample_direct(client, url, files, remaining)
        if len(direct) == limit:
            return direct, f"Đã đọc {len(direct)}/{len(remaining)} ảnh mẫu."

        archives = [(name, url(name)) for name in sorted(files) if PurePosixPath(name).suffix.lower() == ".zip"]
        if archives:
            zipped, message = await asyncio.to_thread(sample_archives, archives, excluded, limit-len(direct), deadline)
            if direct:
                message = f"Đã đọc {len(direct)} ảnh trực tiếp. {message}"
            elif loose and not remaining and message.startswith("ZIP đã kiểm tra không chứa"):
                message = "Đã lấy hết ảnh trực tiếp. ZIP đã kiểm tra không chứa tệp ảnh."
            return direct + zipped, message

        if direct:
            return direct, f"Đã đọc {len(direct)}/{len(remaining)} ảnh mẫu."
        if remaining:
            raise ValueError("Không đọc được ảnh mẫu từ nguồn. Hãy thử lại hoặc chọn nguồn khác.")
        if loose:
            return [], "Đã lấy hết ảnh trực tiếp trong danh sách tệp đã kiểm tra."
        kinds = sorted({PurePosixPath(name).suffix.lower() for name in files} - {""})
        return [], "Chưa thấy tệp ảnh trực tiếp hoặc ZIP. Định dạng tìm thấy: " + ", ".join(kinds[:8])
