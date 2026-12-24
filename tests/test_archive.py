import io
import random
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import requests

from indoor_nav.archive import Archive


URL = "https://example.test/dataset.zip"
SIGNED = "https://storage.test/signed"
ENTRY = "run/A.bag"
PAYLOAD = random.Random(5).randbytes(50_000) + bytes(50_000)


def make_zip():
    buffer = io.BytesIO()
    # Force ZIP64 offsets and a ZIP64 central directory on a small fixture.
    with patch.object(zipfile, "ZIP64_LIMIT", 128), zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("run/", b"")
        archive.writestr(ENTRY, PAYLOAD, zipfile.ZIP_DEFLATED)
        archive.writestr("run/B.bag", b"stored payload" * 10_000)
    return buffer.getvalue()


class RangeServer:
    """A requests.Session.get replacement, including a simulated signed redirect."""

    def __init__(self):
        self.blob = make_zip()
        self.requests = []
        self.etag = '"v1"'
        self.expire = False

    def get(self, url, *, headers, stream, timeout):
        assert stream and headers["Accept-Encoding"] == "identity"
        total = len(self.blob)
        start, stop = headers["Range"].removeprefix("bytes=").split("-")
        first = int(start) if start else total - int(stop)
        end = int(stop) + 1 if start else total
        self.requests.append((url, first, end))
        response = requests.Response()
        response.url = SIGNED
        response.status_code = 403 if self.expire and url == SIGNED else 206
        response.raw = io.BytesIO(self.blob[first:end])
        response.headers["Content-Range"] = f"bytes {first}-{end - 1}/{total}"
        response.headers["ETag"] = self.etag
        return response


class ArchiveTests(unittest.TestCase):
    def test_local_zip64_and_crc(self):
        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as file:
            path = Path(file.name)
            self.addCleanup(path.unlink)
            file.write(make_zip().replace(b"stored payload", b"broken payload", 1))
        with Archive(path) as archive:
            self.assertEqual(list(archive.names()), [ENTRY, "run/B.bag"])
            self.assertEqual(archive.size(ENTRY), len(PAYLOAD))
            self.assertLess(archive.compressed_size(ENTRY), len(PAYLOAD))
            with archive.open(ENTRY) as member:
                self.assertEqual(member.read(), PAYLOAD)
            with archive.open("run/B.bag") as member:
                with self.assertRaisesRegex(zipfile.BadZipFile, "CRC"):
                    member.read()

    @patch("indoor_nav.archive._BLOCK", 8192)
    def test_http_reads_only_selected_member_in_blocks(self):
        server = RangeServer()
        with zipfile.ZipFile(io.BytesIO(server.blob)) as zip_file:
            a = zip_file.getinfo(ENTRY).header_offset
            b = zip_file.getinfo("run/B.bag").header_offset
            directory = zip_file.start_dir
        with patch.object(requests.Session, "get", server.get), Archive(URL) as archive:
            self.assertIn(ENTRY, archive.names())
            self.assertTrue(all(first >= directory for _, first, _ in server.requests))
            with archive.open(ENTRY) as member:
                self.assertEqual(member.read(12), PAYLOAD[:12])
                self.assertLess(sum(end - first for _, first, end in server.requests), b - a)
                self.assertEqual(member.read(), PAYLOAD[12:])
        for _, first, end in server.requests:
            self.assertLessEqual(end - first, 8192)
            self.assertTrue(first >= directory or a <= first < end <= b)

    @patch("indoor_nav.archive.time.sleep")
    def test_refresh_expired_redirect(self, _sleep):
        server = RangeServer()
        with patch.object(requests.Session, "get", server.get), Archive(URL) as archive:
            server.expire = True
            with archive.open(ENTRY) as member:
                self.assertEqual(member.read(), PAYLOAD)
            self.assertEqual(server.requests[-2][0], SIGNED)
            self.assertEqual(server.requests[-1][0], URL)
            self.assertEqual(server.requests[-2][1:], server.requests[-1][1:])

    def test_reject_ignored_or_incorrect_range_before_body(self):
        for status in (200, 206):
            with self.subTest(status=status), patch.object(requests.Session, "get") as get:
                response = get.return_value.__enter__.return_value
                response.status_code = status
                response.headers = {"Content-Range": "bytes 0-97/50000"}
                with self.assertRaises(OSError), Archive(URL):
                    self.fail("Server ignored the range")
                response.iter_content.assert_not_called()

    def test_reject_replaced_zip(self):
        server = RangeServer()
        with patch.object(requests.Session, "get", server.get), Archive(URL) as archive:
            server.etag = '"v2"'
            with self.assertRaisesRegex(OSError, "changed"):
                archive.open(ENTRY)
