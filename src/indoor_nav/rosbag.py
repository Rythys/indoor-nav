"""Forward-only ROS1 v2 reader for files and deflated ZIP members."""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterator
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, NamedTuple

from rosbags.rosbag1 import Writer
from rosbags.rosbag1.reader import (
    Header,
    ReaderError,
    RecordType,
    decompressors,
    read_bytes,
    read_uint32,
)
from rosbags.typesys import Stores, get_types_from_msg, get_typestore
from rosbags.typesys.msg import normalize_msgtype

from .output import staging_directory

_MAGIC = b"#ROSBAG V2.0\n"
_JITTER_NS = 50_000_000
_MAX_CHUNK = 256 * 1024**2


@dataclass(frozen=True, slots=True)
class Message:
    topic: str
    msgtype: str
    time_ns: int
    data: object | None
    window_end_ns: int | None = None  # Absolute cutoff, including unselected topics at origin.


class _Connection(NamedTuple):
    topic: str
    msgtype: str
    definition: str
    md5sum: str
    latching: int | None


def _topic(name: str) -> str:
    return "/" + "/".join(part for part in name.split("/") if part)


def _chunks(stream: BinaryIO) -> Iterator[BytesIO]:
    # rosbags.Reader normally seeks to the index and then back to the data.
    # On a deflated member that would decompress the whole run even for t=0.
    if read_bytes(stream, len(_MAGIC)) != _MAGIC:
        raise ReaderError("Expected a ROS1 v2.0 bag")
    header = Header.read(stream, RecordType.BAGHEADER)
    if header.get("encryptor") or not header.get_uint64("index_pos"):
        raise ReaderError("Expected a finalized, unencrypted ROS1 bag")
    padding = read_uint32(stream)
    if padding > _MAX_CHUNK:
        raise ReaderError("Invalid bag header padding")
    read_bytes(stream, padding)
    remaining = header.get_uint32("chunk_count")
    while remaining:
        header = Header.read(stream)
        op = header.get_uint8("op")
        length = read_uint32(stream)
        if length > _MAX_CHUNK:
            raise ReaderError("ROS record exceeds the 256 MiB limit")
        if op == RecordType.IDXDATA:
            read_bytes(stream, length)
            continue
        if op != RecordType.CHUNK:
            raise ReaderError(f"Unexpected top-level record {op}")
        compression = header.get_string("compression")
        if compression not in decompressors:
            raise ReaderError(f"Unsupported ROS compression {compression!r}")
        if header.get_uint32("size") > _MAX_CHUNK:
            raise ReaderError("Uncompressed ROS chunk exceeds the 256 MiB limit")
        data = decompressors[compression](read_bytes(stream, length))
        if len(data) != header.get_uint32("size"):
            raise ReaderError("Bad uncompressed ROS chunk length")
        remaining -= 1
        with BytesIO(data) as chunk:
            del data
            yield chunk

    # Complete runs reach EOF (including the trailing index) for ZIP CRC checking.
    while stream.read(64 * 1024):
        pass


def _records(
    stream: BinaryIO, topics: set[str] | None, decode: bool
) -> Iterator[tuple[int, _Connection | None, bytes]]:
    connections: dict[int, _Connection] = {}
    for chunk in _chunks(stream):
        size = len(chunk.getvalue())
        while chunk.tell() < size:
            header = Header.read(chunk)
            op = header.get_uint8("op")
            cid = header.get_uint32("conn")
            if op == RecordType.CONNECTION:
                details = Header.read(chunk)
                connections[cid] = _Connection(
                    _topic(header.get_string("topic")),
                    normalize_msgtype(details.get_string("type")),
                    details.get_string("message_definition"),
                    details.get_string("md5sum"),
                    int(details["latching"]) if details.get("latching") else None,
                )
                continue
            if op != RecordType.MSGDATA or cid not in connections:
                raise ReaderError(f"Unexpected record {op} for connection {cid}")
            conn = connections[cid]
            length = read_uint32(chunk)
            if chunk.tell() + length > size:
                raise ReaderError("Message extends past end of ROS chunk")
            selected = topics is None or conn.topic in topics
            if selected and decode:
                payload = read_bytes(chunk, length)
            else:
                chunk.seek(length, 1)  # Only inside the current in-memory chunk.
                payload = b""
            # Keep skipped timestamps for the shared time origin and watermark.
            yield header.get_time("time"), conn if selected else None, payload


def _window(
    records: Iterator[tuple[int, _Connection | None, bytes]],
    start_ns: int,
    duration_ns: int | None,
) -> Iterator[tuple[int, _Connection, bytes, int | None]]:
    """Reorder small recorder jitter, including across chunk boundaries."""
    first, latest = math.inf, 0
    pending = []
    buffered_bytes = 0
    for seq, (t, conn, raw) in enumerate(records):
        if t < latest - _JITTER_NS:
            raise ReaderError("Bag time moved backwards by more than 50 ms")
        first, latest = min(first, t), max(latest, t)
        start = first + start_ns
        stop = math.inf if duration_ns is None else start + duration_ns
        if latest - _JITTER_NS > stop:
            break
        # An earlier record can still shift the time origin in the first 50 ms.
        if conn is not None and start - _JITTER_NS <= t <= stop:
            heapq.heappush(pending, (t, seq, conn, raw))
            buffered_bytes += len(raw)
            if len(pending) > 65536 or buffered_bytes > 128 * 1024**2:
                raise ReaderError("ROS reorder buffer full, check clock or select fewer topics")
        while pending and pending[0][0] <= latest - _JITTER_NS:
            stamp, _, connection, payload = heapq.heappop(pending)
            buffered_bytes -= len(payload)
            if start <= stamp <= stop:
                yield stamp, connection, payload, None if duration_ns is None else stop

    while pending:
        stamp, _, connection, payload = heapq.heappop(pending)
        if start <= stamp <= stop:
            yield stamp, connection, payload, None if duration_ns is None else stop


def _selected(stream, topics, start_s, duration_s, decode):
    if not math.isfinite(start_s) or start_s < 0:
        raise ValueError("start_s must be finite and nonnegative")
    if duration_s is not None and (not math.isfinite(duration_s) or duration_s < 0):
        raise ValueError("duration_s must be finite and nonnegative")
    selected = None if topics is None else {_topic(name) for name in topics}
    duration_ns = None if duration_s is None else round(duration_s * 1e9)
    records = _records(stream, selected, decode)
    return _window(records, round(start_s * 1e9), duration_ns)


def extract(
    stream: BinaryIO,
    output: Path,
    topics: set[str],
    *,
    start_s: float = 0,
    duration_s: float | None = None,
) -> int:
    """Write a reusable small bag, preserving selected binary messages verbatim."""
    if not topics or output.suffix != ".bag":
        raise ValueError("Select topics and specify a .bag output")
    if output.exists():
        raise FileExistsError(output)
    with staging_directory(output.parent) as temp:
        path = temp / output.name
        connections = {}
        count = 0
        with Writer(path) as writer:
            for t, conn, payload, _ in _selected(stream, topics, start_s, duration_s, True):
                if conn not in connections:
                    connections[conn] = writer.add_connection(
                        conn.topic,
                        conn.msgtype,
                        msgdef=conn.definition,
                        md5sum=conn.md5sum,
                        latching=conn.latching,
                    )
                writer.write(connections[conn], t, payload)
                count += 1
        missing = {_topic(n) for n in topics} - {c.topic for c in connections}
        if missing:
            raise ValueError(f"No messages in selection for {sorted(missing)}")
        path.rename(output)
    return count


def iter_messages(
    stream: BinaryIO,
    topics: set[str] | None = None,
    *,
    start_s: float = 0.0,
    duration_s: float | None = None,
    decode: bool = True,
) -> Iterator[Message]:
    """Read an inclusive bag-time interval relative to the first message of any topic.

    Times are ROS recording timestamps, independent of optional sensor headers.
    Unselected messages and those outside the interval are never deserialized.
    Up to 50 ms of recorder disorder is supported. The caller owns the stream.
    """
    records = _selected(stream, topics, start_s, duration_s, decode)
    store = get_typestore(Stores.ROS1_NOETIC) if decode else None
    for t, conn, raw, stop in records:
        data = None
        if store is not None:
            if conn.msgtype not in store.types:
                store.register(get_types_from_msg(conn.definition, conn.msgtype))
            data = store.deserialize_ros1(raw, conn.msgtype)
        yield Message(conn.topic, conn.msgtype, t, data, stop)
