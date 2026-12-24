"""Download one Talbot UGV run. Use --browser or pass the temporary URL on stdin."""

import argparse
import struct
import sys
import time
import zipfile
import zlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from indoor_nav.dataset import Dataset

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", type=int, default=81)
parser.add_argument("--browser", action="store_true")
args = parser.parse_args()
if args.browser:
    from indoor_nav.illinois import robot_url

    url = robot_url()
else:
    url = sys.stdin.readline().strip()
if not url.startswith("https://medusa-main.s3.us-east-2.amazonaws.com/"):
    sys.exit("Expected a direct Illinois Data Bank S3 download URL on stdin")
root = Path("data")
root.mkdir(exist_ok=True)
with Dataset(url) as ds:
    name = ds.resolve(f"Robot_Dataset/Talbot_UGV/magpie2Dataset_{args.run}.bag")
    if (root / Path(name).name).exists():
        sys.exit(f"Already present: {name}")
    size = ds.sizes(name)[0]
    print(name, size, flush=True)
    info = ds.archive._zip.getinfo(name)
    src = ds.archive._zip.fp
    # Avoid reading the first 8 MiB twice when locating the local header.
    header = src._get(info.header_offset, 30)
    if header[:4] != b"PK\x03\x04":
        sys.exit("Invalid ZIP local header")
    begin = info.header_offset + 30 + sum(struct.unpack_from("<HH", header, 26))
    total = src._length
    etag = src._etag
    print(begin, info.compress_type, info.CRC, flush=True)
    trial = Path(name).stem.split("_")[-1]
    metadata = f"Robot_Dataset/Talbot_UGV/MetaData_{trial}.yml"
    with ds.open(metadata) as f:
        (root / Path(metadata).name).write_bytes(f.read())

if info.compress_type != zipfile.ZIP_DEFLATED:
    sys.exit("Expected a deflated member")
block = 4 * 1024**2
cache = root / f"blocks_{info.CRC}"
cache.mkdir(exist_ok=True)


def get(i):
    p = cache / str(i)
    first = begin + i * block
    last = min(first + block, begin + size) - 1
    if p.exists() and p.stat().st_size == last - first + 1:
        return i
    for attempt in range(5):
        try:
            with requests.get(
                url,
                headers={"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"},
                stream=True,
                timeout=(12, 35),
            ) as r:
                if (
                    r.status_code != 206
                    or r.headers.get("Content-Range") != f"bytes {first}-{last}/{total}"
                ):
                    raise IOError(r.status_code)
                if etag and r.headers.get("ETag") != etag:
                    raise IOError("Object changed")
                b = r.content
                if len(b) != last - first + 1:
                    raise IOError("short read")
                p.write_bytes(b)
                return i
        except (requests.RequestException, OSError) as exc:
            print(i, type(exc).__name__, flush=True)
            time.sleep(2)
    raise IOError(i)


count = (size + block - 1) // block
with ThreadPoolExecutor(5) as pool:
    for j, f in enumerate(as_completed([pool.submit(get, i) for i in range(count)])):
        f.result()
        if j % 10 == 0:
            print(j + 1, count, flush=True)
z = zlib.decompressobj(-15)
crc = 0
tmp = root / (Path(name).name + ".partial")
with tmp.open("wb") as out:
    for i in range(count):
        b = z.decompress((cache / str(i)).read_bytes())
        crc = zlib.crc32(b, crc)
        out.write(b)
if not z.eof or crc != info.CRC or tmp.stat().st_size != info.file_size:
    sys.exit("Incomplete or corrupt member, retained compressed blocks for diagnosis")
tmp.rename(root / Path(name).name)
for i in range(count):
    (cache / str(i)).unlink()
cache.rmdir()
print("CRC OK", name)
