"""A common bounded-memory API for folders, ROS1 files and ZIP64 archives."""

from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from .archive import Archive, DEFAULT_URL
from .rosbag import Message, iter_messages


class Dataset:
    """Open one source, then iterate selected runs. Does not read bags on entry."""

    def __init__(self, source: str | Path = DEFAULT_URL):
        self.source = source
        self.archive = None

    def __enter__(self):
        with ExitStack() as stack:
            source = str(self.source)
            if source.startswith(("https://", "http://")) or source.lower().endswith(".zip"):
                self.archive = stack.enter_context(Archive(self.source))
                self.names = tuple(self.archive.names())
            else:
                path = Path(self.source).resolve(strict=True)
                if path.is_file():
                    self.root, self.names = path.parent, (path.name,)
                else:
                    self.root = path
                    self.names = tuple(
                        p.relative_to(path).as_posix()
                        for p in path.rglob("*")
                        if p.is_file() and p.resolve().is_relative_to(path)
                    )
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        self._stack.close()

    def bags(self) -> Iterator[str]:
        return (n for n in self.names if n.lower().endswith(".bag"))

    def resolve(self, run: str | int | None = None) -> str:
        """Accept exact member, unique basename, or MagPIE2 trial number."""
        if run is not None and str(run) in self.names:
            return str(run)
        key = f"magpie2Dataset_{run}.bag" if str(run).isdigit() else str(run)
        if str(run).isdigit() and f"Robot_Dataset/Talbot_UGV/{key}" in self.names:
            return f"Robot_Dataset/Talbot_UGV/{key}"
        matches = [n for n in self.bags() if run is None or PurePosixPath(n).name == key]
        if len(matches) != 1:
            raise ValueError(f"{len(matches)} bags match {run!r}. Select an exact name from list.")
        return matches[0]

    def sizes(self, name: str) -> tuple[int, int]:
        name = self.resolve(name)
        if self.archive:
            return self.archive.compressed_size(name), self.archive.size(name)
        size = (self.root / name).stat().st_size
        return size, size

    def open(self, name: str) -> BinaryIO:
        """Open an exact member, including associated YAML and calibration files."""
        name = self.resolve(name)
        if self.archive:
            return self.archive.open(name)
        return (self.root / name).open("rb")

    def messages(
        self,
        run: str | int | None = None,
        topics: set[str] | None = None,
        *,
        start_s: float = 0,
        duration_s: float | None = None,
        decode: bool = True,
    ) -> Iterator[Message]:
        with self.open(self.resolve(run)) as stream:
            yield from iter_messages(
                stream, topics, start_s=start_s, duration_s=duration_s, decode=decode
            )


def inspect_topics(messages: Iterator[Message]) -> dict[str, dict]:
    """Summarize an interval online, including raw rates without parsing images."""
    stats = {}
    for msg in messages:
        row = stats.setdefault(msg.topic, dict(type=msg.msgtype, count=0, first_ns=msg.time_ns))
        if row["count"]:
            dt = msg.time_ns - row["last_ns"]
            row["min_dt_ns"] = min(row.get("min_dt_ns", dt), dt)
            row["max_dt_ns"] = max(row.get("max_dt_ns", dt), dt)
        header = getattr(msg.data, "header", None)
        if header is not None:
            row.setdefault("frame_id", header.frame_id)
            stamp = header.stamp.sec * 10**9 + header.stamp.nanosec
            offset = msg.time_ns - stamp
            row["min_bag_minus_header_ns"] = min(row.get("min_bag_minus_header_ns", offset), offset)
            row["max_bag_minus_header_ns"] = max(row.get("max_bag_minus_header_ns", offset), offset)
            if "last_header_ns" in row:
                dt = stamp - row["last_header_ns"]
                row["min_header_dt_ns"] = min(row.get("min_header_dt_ns", dt), dt)
                row["max_header_dt_ns"] = max(row.get("max_header_dt_ns", dt), dt)
            row["last_header_ns"] = stamp
        row["count"] += 1
        row["last_ns"] = msg.time_ns
    for row in stats.values():
        span = row["last_ns"] - row["first_ns"]
        row["hz"] = round((row["count"] - 1) * 1e9 / span, 3) if span else None
    return stats
