"""Extract selected Talbot channels from a local ZIP or parallel HTTP ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
import requests
import threading
import zipfile
from indoor_nav.archive import Archive, _RangeFile
from indoor_nav.illinois import robot_url
from indoor_nav.rosbag import extract
from indoor_nav.magpie import Channels

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--archive", type=Path, help="Local Robot_Dataset.zip")
parser.add_argument("selections", nargs="+", metavar="RUN:SECONDS")
args = parser.parse_args()
url = args.archive or robot_url()
local = threading.local()
with Archive(url) as arc, ThreadPoolExecutor(10) as pool:
    src = arc._zip.fp
    for selection in args.selections:
        number, seconds = map(int, selection.split(":"))
        root = Path("data/survey" if seconds else "data/full")
        root.mkdir(exist_ok=True, parents=True)
        name = f"Robot_Dataset/Talbot_UGV/magpie2Dataset_{number}.bag"
        dest = root / f"talbot_{number}.bag"
        if dest.exists():
            if not seconds and not dest.with_suffix(".crc").is_file():
                raise ValueError(f"Existing bag without CRC receipt: {dest}")
            continue
        info = arc._zip.getinfo(name)
        size = info.compress_size
        topics = Channels().topics | {"/mag_chatter_B1"}
        receipt = f"{info.CRC:08x} {size} {info.file_size}\n"
        block = 4 * 1024**2
        tmp = dest.with_suffix(".partial.bag")
        if args.archive:
            with arc.open(name) as z:
                count = extract(z, tmp, topics, duration_s=seconds or None)
                if not seconds:
                    while z.read(block):
                        pass  # ZipExtFile checks CRC at EOF.
            tmp.replace(dest)
            if not seconds:
                dest.with_suffix(".crc").write_text(receipt)
            print("DONE", number, count, dest.stat().st_size, flush=True)
            continue
        header = src._get(info.header_offset, 30)
        assert header[:4] == b"PK\x03\x04" and info.compress_type == 8
        offset = info.header_offset + 30 + sum(struct.unpack_from("<HH", header, 26))
        cache = root / f"cache_{info.CRC}"
        cache.mkdir(exist_ok=True)

        def fetch(i, cache=cache, offset=offset, size=size):
            if not hasattr(local, "session"):
                local.session = requests.Session()
            n = min(block, size - i * block)
            file = cache / str(i)
            if not file.exists() or file.stat().st_size != n:
                r = _RangeFile.__new__(_RangeFile)
                r._length, r._etag, r._url, r._source, r._session = (
                    src._length,
                    src._etag,
                    url,
                    url,
                    local.session,
                )
                file.write_bytes(r._get(offset + i * block, n))
            return file

        class Sequential:
            def __init__(self):
                self.pending = {}
                self.pos = 0
                self.count = (size + block - 1) // block

            def seekable(self):
                return False

            def read(self, n):
                out = bytearray()
                while n > 0 and self.pos < size:
                    i, p = divmod(self.pos, block)
                    for k in range(i, min(i + 12, self.count)):
                        if k not in self.pending:
                            self.pending[k] = pool.submit(fetch, k)
                    if p == 0:
                        self.b = self.pending[i].result().read_bytes()
                        if i % 20 == 0:
                            print(number, i, self.count, flush=True)
                    piece = self.b[p : p + n]
                    self.pos += len(piece)
                    n -= len(piece)
                    out.extend(piece)
                return bytes(out)

        stream = Sequential()
        with zipfile.ZipExtFile(stream, "r", info) as z:
            count = extract(z, tmp, topics, duration_s=seconds or None)
            if not seconds:
                while z.read(block):
                    pass
                # ZipExtFile verifies CRC on EOF. tell() requires seekable input.
                if stream.pos != size:
                    raise IOError("Incomplete member")
            tmp.replace(dest)
            if not seconds:
                dest.with_suffix(".crc").write_text(receipt)
        for task in stream.pending.values():
            task.result()
        print("DONE", number, count, stream.pos, size, dest.stat().st_size, flush=True)
        for i in stream.pending:
            (cache / str(i)).unlink()
        cache.rmdir()
