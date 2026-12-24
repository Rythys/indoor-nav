"""Survey Talbot starts from small compressed prefixes. Save provisional XY fixes only."""

import sys
import json
import struct
import zlib
import io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from indoor_nav.archive import Archive, _RangeFile
from indoor_nav.illinois import robot_url
from indoor_nav.rosbag import iter_messages
from indoor_nav.magpie import Channels, Reference
import requests
from rosbags.rosbag1 import ReaderError

root = Path("data/survey")
root.mkdir(exist_ok=True, parents=True)
ch = Channels()
url = robot_url()
with Archive(url) as arc:
    items = {
        int(Path(n).stem.split("_")[-1]): arc._zip.getinfo(n)
        for n in arc.names()
        if "/Talbot_UGV/" in n and n.endswith(".bag") and Path(n).stem.split("_")[-1].isdigit()
    }
    print(len(items), [n for n in arc.names() if "mapping" in n.lower()], flush=True)
    total = arc._zip.fp._length
    tag = arc._zip.fp._etag
    (root / "sizes.json").write_text(
        json.dumps({i: x.compress_size for i, x in items.items()}, indent=2)
    )


def survey(i):
    inf = items[i]
    size = int(sys.argv[1]) * 1024**2
    assert inf.compress_type == 8
    try:
        with requests.Session() as sess:
            f = _RangeFile.__new__(_RangeFile)
            f._session = sess
            f._source = f._url = url
            f._length = total
            f._etag = tag
            b = f._get(inf.header_offset, min(size, inf.compress_size))
        start = 30 + sum(struct.unpack_from("<HH", b, 26))
        raw = zlib.decompressobj(-15).decompress(b[start:])
        ref = Reference(ch)
        xy = []
        try:
            for m in iter_messages(io.BytesIO(raw), ch.topics - {ch.imu}):
                p = ref.observe(m)
                if p is not None:
                    xy.append([m.time_ns, *p.p[:2]])
        except ReaderError as e:
            # A compressed prefix normally ends mid-chunk.
            if not str(e).startswith("Got only"):
                raise
        if not xy:
            print(i, "no fix", flush=True)
            return
        (root / f"{i}_{sys.argv[1]}.json").write_text(json.dumps(xy))
        print(
            i, round(inf.compress_size / 1e6), len(xy), [round(v, 2) for v in xy[0][1:]], flush=True
        )
    except Exception as e:
        print(i, type(e).__name__, flush=True)


with ThreadPoolExecutor(5) as pool:
    list(pool.map(survey, map(int, sys.argv[2:])))
