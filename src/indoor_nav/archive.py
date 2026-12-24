"""Open individual files in a local or HTTP ZIP/ZIP64 without extracting the archive."""

from __future__ import annotations

import io
import re
import time
from bisect import bisect_right
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipExtFile, ZipFile

import requests

DEFAULT_URL = "https://databank.illinois.edu/datafiles/axt5g/download"
_BLOCK = 8 * 1024**2
_TAIL = 98  # End of central directory + ZIP64 locator and ZIP64 end record.


class _RangeFile(io.RawIOBase):
    """Seekable stream for zipfile. Keep just one block of compressed data."""

    def __init__(self, source: str, session: requests.Session):
        self._source = self._url = source
        self._session = session
        self._etag = None
        self._length = 0
        self._pos = 0
        self._limits: list[int] = []
        self._block = self._get(None, _TAIL)
        self._start = self._length - len(self._block)

    def limit_prefetch(self, archive: ZipFile) -> None:
        # A local header may have unknown size fields. Stop read-ahead at
        # the next member's header, even for very small members.
        self._limits = sorted(info.header_offset for info in archive.infolist())
        self._limits.extend([archive.start_dir, self._length])

    def _get(self, start: int | None, size: int) -> bytes:
        span = f"-{size}" if start is None else f"{start}-{start + size - 1}"
        headers = {"Range": f"bytes={span}", "Accept-Encoding": "identity"}
        if self._etag:
            headers["If-Range"] = self._etag
        for attempt in range(3):
            try:
                # stream=True is essential: a server ignoring Range might
                # otherwise download hundreds of GB before we see its status.
                with self._session.get(
                    self._url, headers=headers, stream=True, timeout=(15, 60)
                ) as response:
                    if self._url == DEFAULT_URL and response.status_code in (202, 403):
                        raise ValueError(
                            f"Illinois refused direct access (HTTP {response.status_code}). "
                            "Set MAGPIE2_URL to an authorized HTTPS ZIP URL or use --source."
                        )
                    if response.status_code in (403, 429) or response.status_code >= 500:
                        response.raise_for_status()
                    data = self._validate_and_read(response, start, size)
                    self._url = response.url  # Reuse the temporary signed URL.
                    return data
            except requests.RequestException as exc:
                if attempt == 2:
                    status = (
                        exc.response.status_code if exc.response is not None else type(exc).__name__
                    )
                    raise OSError(f"Could not fetch ZIP range {span} ({status})") from None
                self._url = self._source  # Renew an expired redirect on retry.
                time.sleep(0.5 * 2**attempt)

    def _validate_and_read(
        self, response: requests.Response, start: int | None, size: int
    ) -> bytes:
        if response.status_code != 206:
            raise OSError(f"Expected HTTP 206 for ZIP range, got {response.status_code}")
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise OSError("HTTP content encoding would invalidate ZIP offsets")
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        if not match:
            raise OSError("Invalid HTTP Content-Range")
        first, last, total = map(int, match.groups())
        expected = max(0, total - size) if start is None else start
        if first != expected or last != min(expected + size, total) - 1:
            raise OSError("HTTP Content-Range does not match request")
        etag = response.headers.get("ETag")
        if self._length and (total != self._length or (self._etag and etag != self._etag)):
            raise OSError("Remote ZIP changed during reading")

        data = bytearray()
        for piece in response.iter_content(chunk_size=256 * 1024):
            data.extend(piece)
            if len(data) > last - first + 1:
                raise OSError("Oversized HTTP range response")
        if len(data) != last - first + 1:
            raise requests.ConnectionError("Truncated HTTP range response")
        self._length = total
        self._etag = etag if etag and not etag.startswith("W/") else None
        return bytes(data)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        position = (0, self._pos, self._length)[whence] + offset
        if position < 0:
            raise OSError("Negative seek in ZIP")
        self._pos = position
        return position

    def readinto(self, buffer) -> int:
        target = memoryview(buffer)
        count = 0
        while count < len(target) and self._pos < self._length:
            i = self._pos - self._start
            if not 0 <= i < len(self._block):
                if self._limits:
                    limit = self._limits[bisect_right(self._limits, self._pos)]
                else:
                    # zipfile is reading the directory. Request exactly its bytes.
                    limit = min(self._pos + len(target) - count, self._length)
                self._block = self._get(self._pos, min(_BLOCK, limit - self._pos))
                self._start = self._pos
                i = 0
            n = min(len(target) - count, len(self._block) - i)
            target[count : count + n] = memoryview(self._block)[i : i + n]
            count += n
            self._pos += n
        return count


class Archive:
    """Read selected members inside a context. CRC is checked at member EOF."""

    def __init__(self, source: str | Path = DEFAULT_URL):
        self.source = source

    def __enter__(self) -> Archive:
        with ExitStack() as stack:
            source = self.source
            if isinstance(source, str) and source.startswith(("https://", "http://")):
                session = stack.enter_context(requests.Session())
                source = stack.enter_context(_RangeFile(source, session))
            self._zip = stack.enter_context(ZipFile(source))
            if isinstance(source, _RangeFile):
                source.limit_prefetch(self._zip)
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc) -> None:
        self._stack.close()

    def names(self) -> Iterator[str]:
        return (info.filename for info in self._zip.infolist() if not info.is_dir())

    def size(self, name: str) -> int:
        return self._zip.getinfo(name).file_size

    def compressed_size(self, name: str) -> int:
        return self._zip.getinfo(name).compress_size

    def open(self, name: str) -> ZipExtFile:
        info = self._zip.getinfo(name)
        if info.is_dir():
            raise IsADirectoryError(name)
        return self._zip.open(info)
