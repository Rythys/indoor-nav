"""Compare sensor timestamps with bag times on Talbot runs, without fitting a clock offset."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
from rosbags.rosbag1 import Reader

from indoor_nav.dataset import Dataset
from indoor_nav.magpie import Channels, Reference

matplotlib.use("Agg")
from matplotlib import pyplot as plt

CH = Channels()
TOPICS = {
    CH.start_to_device: "Tango",
    CH.map_to_start: "Map",
    CH.imu: "IMU B1",
    "/mag_chatter_B1": "Mag B1",
}


def analyze(run, ax):
    with Reader(Path(f"data/magpie2Dataset_{run}.bag")) as bag:
        origin = bag.start_time
        duration = bag.duration / 1e9
        counts = {c.topic: c.msgcount for c in bag.connections}
    path = Path(f"data/talbot_{run}.bag")
    with Reader(path) as slim:
        for connection in slim.connections:
            if counts[connection.topic] != connection.msgcount:
                raise ValueError(f"Count mismatch for {connection.topic}")
    times = defaultdict(list)
    events = {}
    with Dataset(path) as ds:
        for m in ds.messages(topics=set(TOPICS)):
            h = m.data.header.stamp
            stamp = h.sec * 10**9 + h.nanosec
            times[m.topic].append((stamp, m.time_ns))
            if m.topic in (CH.start_to_device, CH.map_to_start):
                key = stamp, m.topic
                if key in events and events[key].data.transform != m.data.transform:
                    raise ValueError(f"Conflicting transforms at {key}")
                events[key] = m
    result = {"duration_s": duration, "topics": {}}
    windows = []
    for (topic, label), color in zip(TOPICS.items(), ["#bb4229", "#7954a4", "#006d77", "#c48710"]):
        header, recorded = np.array(times[topic], dtype=np.int64).T
        delay = (recorded - header) / 1e9
        t = (header - origin) / 1e9
        result["topics"][label] = {
            "messages": len(header),
            "unique": len(np.unique(header)),
            "backwards": int((np.diff(header) < 0).sum()),
            "header_start_s": float(t.min()),
            "header_end_s": float(t.max()),
            "header_span_s": float(np.ptp(t)),
            "max_header_gap_s": float(np.diff(np.unique(t)).max(initial=0)),
            "bag_minus_header_s_min_median_p95_max": np.quantile(delay, [0, 0.5, 0.95, 1]).tolist(),
        }
        if topic != CH.map_to_start:
            windows.append((t.min(), t.max()))
        ax.scatter(t, delay, s=5, color=color, label=label, alpha=0.72, linewidths=0)
    reference = Reference(CH)
    poses = []
    for (stamp, _), m in sorted(events.items()):
        pose = reference.observe(m)
        if pose is not None:
            poses.append((stamp, *pose.p, *pose.r.as_quat()))
    if not poses or not np.isfinite(poses).all():
        raise ValueError("Missing or invalid map poses")
    windows.append(((poses[0][0] - origin) / 1e9, (poses[-1][0] - origin) / 1e9))
    result["map_poses"] = len(poses)
    result["overlap_s"] = max(0.0, min(x[1] for x in windows) - max(x[0] for x in windows))
    target = Path(f"data/talbot_{run}_header.tum")
    content = "".join(
        f"{t // 10**9}.{t % 10**9:09d} " + " ".join(map(str, row)) + "\n" for t, *row in poses
    )
    if not target.exists():
        target.write_text(content, encoding="ascii")
    elif target.read_text(encoding="ascii") != content:
        raise ValueError(f"Existing trajectory differs: {target}")
    ax.set_title(f"Проезд № {run}   ·   {duration:.2f} с", loc="left")
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)
    ax.set_xlabel("Время датчика от начала записи, с")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=int, nargs="+")
    args = parser.parse_args()
    fig, axes = plt.subplots(
        1, len(args.runs), figsize=(6 * len(args.runs), 4), squeeze=False, sharey=True
    )
    results = {run: analyze(run, ax) for run, ax in zip(args.runs, axes[0])}
    axes[0, 0].set_ylabel("Время записи − время датчика, с")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        frameon=False,
        markerscale=3,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    base = Path("results") / ("sync_" + "_".join(map(str, args.runs)))
    base.parent.mkdir(exist_ok=True)
    fig.savefig(base.with_suffix(".png"), dpi=150)
    base.with_suffix(".json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
