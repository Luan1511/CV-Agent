"""Bounded, read-only access to ZIP members on a dataset host."""
from collections import OrderedDict
from contextlib import contextmanager
from io import BytesIO, SEEK_CUR, SEEK_END, SEEK_SET
from pathlib import PurePosixPath
import re
from stat import S_ISLNK
from time import monotonic
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import httpx

MIB = 1024 * 1024
BLOCK_SIZE = 512 * 1024
ZIP_DOWNLOAD_LIMIT = 32 * MIB
ZIP_REQUEST_BUDGET = 64 * MIB
ZIP_READ_LIMIT = 13 * MIB
CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")


class ArchiveError(ValueError):
    """The source archive cannot be read within the sampling limits."""


def stream_bytes(response: httpx.Response, limit: int, deadline: float) -> bytes:
    size = response.headers.get("Content-Length", "")
    if size.isdecimal() and int(size) > limit:
        raise ArchiveError("ZIP vượt giới hạn tải cho lượt lấy mẫu.")
    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
        raise ArchiveError("Nguồn ZIP gửi nội dung không hỗ trợ đọc theo vị trí.")
    buffer = bytearray()
    for block in response.iter_bytes(chunk_size=64 * 1024):
        if monotonic() >= deadline or len(buffer) + len(block) > limit:
            raise ArchiveError("ZIP vượt thời gian hoặc dung lượng lấy mẫu.")
        buffer.extend(block)
    return bytes(buffer)


def time_left(deadline: float) -> float:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise ArchiveError("Đã hết thời gian đọc ZIP.")
    return min(12, remaining)


class RemoteZip:
    """Seekable byte ranges for Python's ZipFile without downloading the whole archive."""

    def __init__(self, client, url, length: int, etag: str | None, deadline: float):
        self.client = client
        self.url = url
        self.length = length
        self.etag = etag
        self.deadline = deadline
        self.offset = 0
        self.bytes_left = ZIP_REQUEST_BUDGET
        self.cache: OrderedDict[int, bytes] = OrderedDict()

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=SEEK_SET):
        if whence == SEEK_CUR:
            offset += self.offset
        elif whence == SEEK_END:
            offset += self.length
        elif whence != SEEK_SET:
            raise ValueError("Unsupported ZIP seek.")
        if offset < 0:
            raise OSError("Negative ZIP offset.")
        self.offset = offset
        return offset

    def _block(self, start):
        if start in self.cache:
            self.cache.move_to_end(start)
            return self.cache[start]
        stop = min(self.length, start + BLOCK_SIZE)
        size = stop - start
        if size > self.bytes_left:
            raise ArchiveError("ZIP vượt giới hạn tải cho lượt lấy mẫu.")
        headers = {"Accept-Encoding": "identity", "Range": f"bytes={start}-{stop-1}"}
        with self.client.stream("GET", self.url, headers=headers, timeout=time_left(self.deadline)) as response:
            response.raise_for_status()
            if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{stop-1}/{self.length}":
                raise ArchiveError("Nguồn trả về đoạn ZIP không đúng vị trí.")
            if self.etag and response.headers.get("ETag") not in (None, self.etag):
                raise ArchiveError("Tệp ZIP thay đổi trong lúc đọc.")
            data = stream_bytes(response, size, self.deadline)
        if len(data) != size:
            raise ArchiveError("Đoạn ZIP bị cắt ngắn.")
        self.bytes_left -= size
        self.cache[start] = data
        if len(self.cache) > 8:
            self.cache.popitem(last=False)
        return data

    def read(self, size=-1):
        stop = self.length if size < 0 else min(self.length, self.offset + size)
        if stop - self.offset > ZIP_READ_LIMIT:
            raise ArchiveError("Mục lục ZIP vượt giới hạn đọc.")
        blocks = []
        while self.offset < stop:
            start = self.offset // BLOCK_SIZE * BLOCK_SIZE
            block = self._block(start)
            end = min(stop, start + len(block))
            blocks.append(block[self.offset-start:end-start])
            self.offset = end
        return b"".join(blocks)


@contextmanager
def open_zip(client: httpx.Client, url: str, deadline: float):
    headers = {"Accept-Encoding": "identity", "Range": "bytes=0-0"}
    with client.stream("GET", url, headers=headers, timeout=time_left(deadline)) as response:
        response.raise_for_status()
        if response.status_code == 206:
            content_range = CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
            if content_range is None or content_range.groups()[:2] != ("0", "0"):
                raise ArchiveError("Nguồn không trả dung lượng ZIP hợp lệ.")
            size = int(content_range[3])
            if size <= ZIP_DOWNLOAD_LIMIT:
                # Download small archives once, so each member can be read without another HTTP call.
                source = None
            else:
                source = RemoteZip(client, response.url, size, response.headers.get("ETag"), deadline)
        elif response.status_code == 200:
            source = BytesIO(stream_bytes(response, ZIP_DOWNLOAD_LIMIT, deadline))
        else:
            raise ArchiveError("Nguồn không trả tệp ZIP.")
    if source is None:
        with client.stream("GET", url, headers={"Accept-Encoding": "identity"}, timeout=time_left(deadline)) as response:
            response.raise_for_status()
            source = BytesIO(stream_bytes(response, ZIP_DOWNLOAD_LIMIT, deadline))
    with ZipFile(source) as archive:
        yield archive


def zip_members(archive: ZipFile) -> dict[str, ZipInfo]:
    if len(archive.infolist()) > 100_000:
        raise ArchiveError("ZIP có quá nhiều tệp để lấy mẫu.")
    members = {}
    for item in archive.infolist():
        name = item.filename
        path = PurePosixPath(name)
        if (item.is_dir() or path.is_absolute() or "\\" in name or ":" in name
                or ".." in path.parts or "__MACOSX" in path.parts or S_ISLNK(item.external_attr >> 16)):
            continue
        members.setdefault(name, item)
    return members


def read_member(archive: ZipFile, item: ZipInfo, limit: int) -> bytes:
    if item.file_size > limit or item.compress_size > limit + 65536:
        raise ArchiveError("Tệp trong ZIP vượt giới hạn lấy mẫu.")
    if item.flag_bits & 1 or item.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
        raise ArchiveError("Tệp trong ZIP dùng mật khẩu hoặc cách nén chưa hỗ trợ.")
    with archive.open(item) as source:
        data = source.read(limit + 1)
    if len(data) > limit:
        raise ArchiveError("Tệp trong ZIP vượt giới hạn lấy mẫu.")
    return data
