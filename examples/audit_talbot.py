"""Reproduce the offline Talbot checks. Run from the project root with local bags only."""

import argparse
import json
from io import StringIO
from itertools import zip_longest
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader

from indoor_nav.dataset import Dataset
from indoor_nav.evaluation import evaluate
from indoor_nav.magpie import Channels, Reference, imu_sample
from indoor_nav.motion import Calibration
from indoor_nav.pipeline import header_messages, propagate, run_baseline

CH = Channels()
REST = 0.3
SCORE = {"max_ref_gap_s": 0.1, "tolerance_s": 0.01, "delta_s": 1.0}


def compare_saved(previous, current):
    """Re-score the original result, without feeding any of its data into propagation."""
    ref = current / "reference.tum"
    if ref.read_bytes() != (previous / "reference.tum").read_bytes():
        raise ValueError("Reference trajectories differ")

    def stamps(folder):
        return [line.split()[0] for line in (folder / "estimate.tum").read_text().splitlines()]

    if stamps(previous) != stamps(current):
        raise ValueError("Different estimate timestamps")
    saved = current.parent / "before_47"
    before = evaluate(ref, previous / "estimate.tum", saved, **SCORE)
    after = json.loads((current / "metrics.json").read_text())

    def pairs(folder):
        return [
            line.rsplit(",", 1)[0] for line in (folder / "rpe.csv").read_text().splitlines()[1:]
        ]

    if pairs(saved) != pairs(current) or before["ape_m"]["count"] != after["ape_m"]["count"]:
        raise ValueError("Different evaluation intervals")
    return {"same_timestamps_and_pairs": True, "before": before, "after": after}


def raw_stream(reader):
    connections = [c for c in reader.connections if c.topic in CH.topics]
    for c, t, payload in reader.messages(connections=connections):
        yield c.topic, t, payload


def camera_check(path, start):
    """Diagnostic only. Compare RealSense RGB frames against the first frame after t0."""
    topic = "/camera/color/image_raw"
    differences = []
    first = None
    with Dataset(path) as ds:
        for m in ds.messages(topics={topic}, duration_s=2):
            d = m.data
            h = d.header.stamp
            dt = (h.sec * 10**9 + h.nanosec - start) * 1e-9
            if dt < 0:
                continue
            if dt > 0.7:
                break
            if d.encoding != "rgb8" or d.step != d.width * 3:
                raise ValueError("Expected packed RealSense RGB8")
            gray = d.data.reshape(-1, 3).mean(axis=1, dtype=np.float32)
            if first is None:
                first = gray
            differences.append((dt, float(np.mean(np.abs(gray - first)))))
    times, mad = np.array(differences).T
    return {
        "frames_in_first_300ms": int(sum(times <= REST)),
        "first_frame_s": times[0],
        "last_frame_in_first_300ms_s": times[times <= REST][-1],
        "max_gray_difference_first_300ms": max(mad[times <= REST]),
        "median_gray_difference_400_to_700ms": float(np.median(mad[times >= 0.4])),
    }


def audit(n, output, verify_cache):
    full = Path(f"data/magpie2Dataset_{n}.bag")
    slim = Path(f"data/talbot_{n}.bag")
    config = json.loads(Path("configs/talbot_b1_approx.json").read_text())
    cal = Calibration.from_dict(**config)
    with Reader(full) as bag, Reader(slim) as cache:
        report = {"topics": {c.topic: [c.msgtype, c.msgcount] for c in bag.connections}}
        origin = bag.start_time
        duration = bag.duration
        cache_delay = cache.start_time - origin
        if verify_cache:
            count = 0
            for raw, copy in zip_longest(raw_stream(bag), raw_stream(cache)):
                if raw != copy:
                    raise ValueError(f"Different B1/Tango message at index {count}")
                count += 1
            report["identical_raw_messages"] = count
    with Dataset(slim) as ds:
        messages = list(header_messages(ds.messages(topics=CH.topics), CH))
    ref = Reference(CH)
    for m in messages:
        pose = ref.observe(m)
        if pose is not None:
            start = m.time_ns
            break
    else:
        raise ValueError("Missing initial pose")
    samples = [
        imu_sample(m, degrees=False)
        for m in messages
        if m.topic == CH.imu and start <= m.time_ns <= start + round(REST * 1e9)
    ]
    f = np.array([s.force for s in samples])
    w = np.array([s.omega for s in samples])
    expected = pose.compose(cal.device_T_imu).r.inv().apply([0, 0, cal.g])
    mean = f.mean(axis=0)
    report.update(
        start_after_bag_s=(start - origin) / 1e9,
        samples=len(f),
        mean_force_norm_m_s2=np.linalg.norm(mean),
        force_std_norm_m_s2=np.linalg.norm(f.std(axis=0)),
        mean_gyro_norm_rad_s=np.linalg.norm(w.mean(axis=0)),
        gyro_std_norm_rad_s=np.linalg.norm(w.std(axis=0)),
        force_vertical_angle_deg=np.degrees(
            np.arctan2(np.linalg.norm(np.cross(mean, expected)), mean @ expected)
        ),
        camera=camera_check(full, start),
    )
    # Exercise the actual rejection path. Never retry a rejected stop with zero velocity.
    with Dataset(slim) as ds:
        try:
            run = run_baseline(
                ds,
                None,
                output,
                CH,
                cal,
                stationary_s=REST,
                evaluation_options=SCORE,
            )
        except ValueError as exc:
            if "IMU inconsistent with rest" not in str(exc):
                raise
            report["stop_check"] = str(exc)
            return report
    report["stop_check"] = "consistent under assumed rest"
    report["evaluation"] = run["evaluation"]
    report["rest_check"] = run["rest_check"]
    for sensor in ("accel", "gyro"):
        key = sensor + "_bias"
        if (
            run["bias_source"] != "fixed_config"
            or run["estimated_or_supplied_" + key] != config[key]
        ):
            raise AssertionError(f"Unexpected bias change: {key}")
    report["fixed_biases_unchanged"] = True
    # Remove both Tango streams after t0, including the leveling window.
    kept = (m for m in messages if m.topic == CH.imu or m.time_ns <= start)
    est, truth = StringIO(), StringIO()
    replay = propagate(kept, CH, cal, est, truth, stationary_s=REST)
    if replay["reference_count"] != 1 or est.getvalue() != (output / "estimate.tum").read_text():
        raise AssertionError("Later reference data affected the estimate")
    report["identical_without_later_tango"] = True
    # Use the original bag's clock even though the compact file starts slightly later.
    # At 29.390 s in trial 47 one B1 header lies ahead of its recording time.
    cutoffs = [round(duration * part / 4) for part in (1, 2, 3)]
    if n == 47:
        cutoffs.append(29_390_000_000)
    report["verified_prefixes_s"] = []
    with Dataset(slim) as ds:
        for cutoff in sorted(cutoffs):
            rows = ds.messages(topics=CH.topics, duration_s=(cutoff - cache_delay) / 1e9)
            prefix = StringIO()
            check = propagate(
                header_messages(rows, CH), CH, cal, prefix, StringIO(), stationary_s=REST
            )
            if check["stop_ns"] > origin + cutoff or not est.getvalue().startswith(
                prefix.getvalue()
            ):
                raise AssertionError(f"Incorrect prefix at {cutoff} ns")
            report["verified_prefixes_s"].append(cutoff / 1e9)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-cache", action="store_true", help="Read entire original bags")
    parser.add_argument("--output", type=Path, default=Path("results/kalibr_b1"))
    parser.add_argument("--before", type=Path, help="Original baseline directory for run 47")
    args = parser.parse_args()
    if args.before and args.before.resolve() in {
        (args.output / name).resolve() for name in ("47", "81", "before_47")
    }:
        parser.error("Choose an output separate from the original baseline")
    args.output.mkdir(parents=True, exist_ok=True)
    for n in (47, 81):
        result = audit(n, args.output / str(n), args.verify_cache)
        if n == 47 and args.before:
            comparison = compare_saved(args.before, args.output / "47")
            (args.output / "comparison_47.json").write_text(
                json.dumps(comparison, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        (args.output / f"check_{n}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        result.pop("topics")
        print(n, json.dumps(result, indent=2))
