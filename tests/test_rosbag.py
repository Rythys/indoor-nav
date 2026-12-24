import io
import struct
import zipfile

import pytest
from rosbags.rosbag1 import ReaderError, Writer
from rosbags.typesys import Stores, get_typestore, get_types_from_msg

from indoor_nav.rosbag import iter_messages


class ForwardOnly(io.BytesIO):
    def seek(self, *args):
        raise AssertionError("Reader must not seek inside ZIP member")

    def read(self, size=-1):
        assert size >= 0, "Unbounded read"
        return super().read(size)


def _bag(path, rows, compression=None):
    store = get_typestore(Stores.ROS1_NOETIC)
    store.register(get_types_from_msg("float64 speed\n", "my_robot/msg/Speed"))
    writer = Writer(path)
    writer.chunk_threshold = 1  # Force connection reuse and jitter across chunks.
    if compression:
        writer.set_compression(compression)
    with writer:
        connections = {
            "speed": writer.add_connection("drive//speed", "my_robot/msg/Speed", typestore=store),
            "image": writer.add_connection("/cam", "sensor_msgs/msg/Image", typestore=store),
            "n": writer.add_connection("/n", "std_msgs/msg/Int32", typestore=store),
        }
        for ms, topic, data in rows:
            writer.write(connections[topic], 10**9 + ms * 10**6, data)
    return path.read_bytes()


@pytest.mark.parametrize("compression", [None, *Writer.CompressionFormat])
def test_stream_selected_custom_type_and_reorder(tmp_path, compression):
    rows = [
        (0, "image", b"invalid image"),  # Unselected, still sets the common time origin.
        (10, "speed", b""),  # Invalid payload before start.
        (30, "speed", struct.pack("<d", 3.0)),
        (20, "speed", struct.pack("<d", 2.0)),
        (30, "speed", struct.pack("<d", 3.5)),
        (31, "speed", b""),  # Invalid payload after end.
        (100, "image", b""),
        (200, "image", bytes(100_000)),
    ]
    stream = ForwardOnly(_bag(tmp_path / "run.bag", rows, compression))
    messages = iter_messages(stream, {"drive/speed"}, start_s=0.02, duration_s=0.01)
    assert stream.tell() == 0
    result = list(messages)
    assert [m.time_ns for m in result] == [1_020_000_000, 1_030_000_000, 1_030_000_000]
    assert all(m.window_end_ns == 1_030_000_000 for m in result)
    assert [m.data.speed for m in result] == [2.0, 3.0, 3.5]
    assert all(m.topic == "/drive/speed" and m.msgtype == "my_robot/msg/Speed" for m in result)
    assert stream.tell() < len(stream.getvalue()) - 100


def test_metadata_only_and_deflated_member(tmp_path):
    rows = [(0, "image", b""), (40, "n", struct.pack("<i", 42))]
    data = _bag(tmp_path / "run.bag", rows)
    metadata = list(iter_messages(ForwardOnly(data), decode=False))
    assert [(m.topic, m.data) for m in metadata] == [("/cam", None), ("/n", None)]
    with zipfile.ZipFile(io.BytesIO(), "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("run.bag", data)
        with archive.open("run.bag") as member:
            results = list(iter_messages(member, {"/n"}))
            assert member.tell() == len(data)
    assert len(results) == 1 and results[0].data.data == 42


def test_jitter_at_the_time_origin(tmp_path):
    data = _bag(tmp_path / "run.bag", [(40, "n", struct.pack("<i", 1)), (0, "image", b"")])
    msgs = list(iter_messages(ForwardOnly(data), {"/n"}, start_s=0.04, duration_s=0))
    assert [m.time_ns for m in msgs] == [1_040_000_000]


def test_reject_bad_stream_or_clock(tmp_path):
    data = _bag(tmp_path / "run.bag", [(100, "image", b""), (0, "image", b"")])
    with pytest.raises(ReaderError, match="backwards"):
        list(iter_messages(ForwardOnly(data), decode=False))
    with pytest.raises(ReaderError):
        list(iter_messages(ForwardOnly(data[:100]), decode=False))
    with pytest.raises(ValueError, match="duration_s"):
        list(iter_messages(ForwardOnly(data), duration_s=-1))
