import json
import zipfile

import numpy as np
import pytest

from examples.make_demo import make_demo
from indoor_nav.dataset import Dataset, inspect_topics
from indoor_nav.magpie import Channels
from indoor_nav.motion import Calibration
from indoor_nav.pipeline import run_baseline
from indoor_nav.rosbag import extract


def test_talbot_selection_and_local_cache(tmp_path, monkeypatch):
    from indoor_nav.cli import default_source

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MAGPIE2_URL", "https://example.test/robot.zip")
    assert default_source("47") == "https://example.test/robot.zip"
    local = tmp_path / "data"
    local.mkdir()
    (local / "talbot_47.bag").touch()
    assert isinstance(default_source("47"), str)
    raw = local / "magpie2Dataset_47.bag"
    raw.touch()
    assert default_source("47").resolve() == raw
    with zipfile.ZipFile("test.zip", "w") as z:
        for folder in ("Talbot_UGV", "Live_Load_Test"):
            z.writestr(f"Robot_Dataset/{folder}/{raw.name}", b"")
    with Dataset("test.zip") as d:
        assert d.resolve(47) == f"Robot_Dataset/Talbot_UGV/{raw.name}"
        with pytest.raises(ValueError, match="2 bags"):
            d.resolve(raw.name)


def test_header_order_and_conflicts():
    from types import SimpleNamespace as NS
    from indoor_nav.rosbag import Message
    from indoor_nav.pipeline import header_messages

    c = Channels()

    def msg(topic, t, value=1):
        return Message(
            topic, "type", 100 - t, NS(header=NS(stamp=NS(sec=1, nanosec=t)), transform=value)
        )

    imu = msg(c.imu, 2)
    ref = msg(c.start_to_device, 2)
    mapping = msg(c.map_to_start, 2)
    events = list(header_messages([imu, ref, mapping, ref, msg(c.start_to_device, 1)], c))
    assert [x.topic for x in events] == [mapping.topic, ref.topic, imu.topic]
    assert all(x.time_ns == 1000000002 for x in events)
    with pytest.raises(ValueError, match="Conflicting"):
        list(header_messages([imu, ref, msg(ref.topic, 2, 3)], c))
    with pytest.raises(ValueError, match="Duplicate"):
        list(header_messages([imu, imu], c))


def test_header_prefix_checks_both_clocks_before_deduplication():
    from types import SimpleNamespace as NS

    from indoor_nav.pipeline import header_messages
    from indoor_nav.rosbag import Message

    c = Channels()

    def row(topic, stamp):
        data = NS(header=NS(stamp=NS(sec=1, nanosec=stamp)))
        return Message(topic, "", 1_000_000_008, data, window_end_ns=1_000_000_010)

    rows = [row(c.imu, 10), row(c.imu, 11), row(c.imu, 11), row(c.start_to_device, 12)]
    assert [m.time_ns for m in header_messages(rows, c)] == [1_000_000_010]


@pytest.fixture
def bag(tmp_path):
    path = tmp_path / "magpie2Dataset_17.bag"
    make_demo(path)
    return path


def test_catalog_inspect_and_extract_without_opening_other_runs(tmp_path, bag):
    source = tmp_path / "robot.zip"
    with zipfile.ZipFile(source, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(bag, "Talbot_UGV/" + bag.name)
        z.writestr("other/magpie2Dataset_18.bag", b"unreadable")
        z.writestr("Talbot_UGV/MetaData_17.yml", b"trial: 17")
    slim = tmp_path / "slim.bag"
    with Dataset(source) as dataset:
        assert len(list(dataset.bags())) == 2
        with pytest.raises(ValueError, match="2 bags"):
            dataset.resolve()
        assert dataset.resolve(17) == dataset.resolve(bag.name)
        with dataset.open("Talbot_UGV/MetaData_17.yml") as stream:
            assert stream.read() == b"trial: 17"
        stats = inspect_topics(dataset.messages(17, duration_s=1, decode=False))
        assert stats["/mag_chatter_B1"]["hz"] == 100
        assert stats[Channels.imu]["count"] == 101
        with dataset.open(dataset.resolve(17)) as stream:
            assert extract(stream, slim, Channels().topics, duration_s=2) == 243
    assert slim.stat().st_size < bag.stat().st_size
    with Dataset(tmp_path) as data:
        stats = inspect_topics(data.messages("slim.bag", decode=False))
        assert stats.keys() == Channels().topics
        assert stats[Channels.imu]["count"] == 201


def test_prefix_is_identical_in_full_run_and_does_not_depend_on_future(tmp_path, bag):
    calibration = Calibration.from_dict({"xyz_m": [0, 0, 0], "xyzw": [0, 0, 0, 1]})
    with Dataset(bag) as dataset:
        for seconds in (2.5, 5, 7.5, 10):
            out = tmp_path / str(seconds)
            run_baseline(
                dataset, None, out, Channels(), calibration, stationary_s=1, duration_s=seconds
            )
            report = json.loads((out / "run.json").read_text())
            assert report["clock"] == "header"
            assert report["imu_count"] == 100 * seconds + 1
            assert report["duration_s"] == pytest.approx(seconds)
    full = (tmp_path / "10" / "estimate.tum").read_bytes()
    for seconds in (2.5, 5, 7.5):
        assert full.startswith((tmp_path / str(seconds) / "estimate.tum").read_bytes())
    est = np.loadtxt(tmp_path / "10" / "estimate.tum")
    ref = np.loadtxt(tmp_path / "10" / "reference.tum")
    np.testing.assert_allclose(est[0, 1:4], [4, -2, 0])
    assert np.linalg.norm(ref[-1, 1:4] - est[-1, 1:4]) < 0.01


def test_missing_topics_leave_no_partial_data(tmp_path, bag):
    with Dataset(bag) as data, data.open(bag.name) as stream:
        with pytest.raises(ValueError, match="No messages"):
            extract(stream, tmp_path / "missing.bag", {"/missing"})
    assert not (tmp_path / "missing.bag").exists()


def test_sensor_clock_diagnostics_and_stale_score_protection(bag, tmp_path):
    with Dataset(bag) as data:
        rows = data.messages(topics={Channels.imu}, duration_s=0.1)
        imu = inspect_topics(rows)[Channels.imu]
        assert imu["max_bag_minus_header_ns"] == imu["min_bag_minus_header_ns"] == 0
        assert imu["min_header_dt_ns"] == imu["max_dt_ns"] == 10_000_000
        output = tmp_path / "new"
        calibration = Calibration.from_dict({"xyz_m": [0, 0, 0], "xyzw": [0, 0, 0, 1]})
        report = run_baseline(
            data, None, output, Channels(), calibration, stationary_s=1, evaluation_options={}
        )
        assert report["evaluation"]["ape_m"]["rmse"] < 0.01
        assert report["evaluation"]["rpe_m"]["count"] == 181
        with pytest.raises(ValueError, match="scores"):
            run_baseline(data, None, output, Channels(), calibration, stationary_s=1)


def test_real_http_ranges_to_ros_bag(bag, tmp_path, monkeypatch):
    """Exercise requests, a signed-style redirect, ZIP central directory and ROS."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from indoor_nav import archive

    monkeypatch.setattr(archive, "_BLOCK", 16 * 1024)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    path = tmp_path / "source.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.write(bag, bag.name, zipfile.ZIP_DEFLATED)
        z.writestr("not_selected.bag", bytes(350_000))
        next_header = z.getinfo("not_selected.bag").header_offset
        directory = z.start_dir
    data = path.read_bytes()
    reads = []

    class Server(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/download":
                self.send_response(302)
                self.send_header("Location", "/source.zip")
                self.end_headers()
                return
            start, end = self.headers["Range"].removeprefix("bytes=").split("-")
            lo = int(start) if start else len(data) - int(end)
            hi = int(end) + 1 if start else len(data)
            reads.append((lo, hi))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {lo}-{hi - 1}/{len(data)}")
            self.send_header("Content-Length", str(hi - lo))
            self.end_headers()
            self.wfile.write(data[lo:hi])

    with ThreadingHTTPServer(("127.0.0.1", 0), Server) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with Dataset(f"http://127.0.0.1:{server.server_port}/download") as source:
                stats = inspect_topics(source.messages(17, {Channels.imu}))
                assert stats[Channels.imu]["count"] == 1001
        finally:
            server.shutdown()
            thread.join()
    assert len(reads) > 3
    assert all(hi <= next_header or lo >= directory for lo, hi in reads)
