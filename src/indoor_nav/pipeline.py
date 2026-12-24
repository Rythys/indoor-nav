"""Single pass over a trial. Separate odometry from the evaluation side channel."""

import json
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import TextIO

import numpy as np

from .magpie import Channels, Reference, header_messages, imu_sample, magnitude
from .motion import Calibration, DeadReckoner, Pose
from .output import staging_directory
from .rosbag import Message

CALIBRATION_MODES = ("config", "kalibr", "kalibr-gyro-rest", "legacy")


def write_tum(file: TextIO, stamp: int, pose: Pose):
    sec, ns = divmod(stamp, 10**9)
    fields = " ".join(f"{n:.12g}" for n in (*pose.p, *pose.r.as_quat()))
    file.write(f"{sec}.{ns:09d} {fields}\n")


def propagate(
    messages: Iterable[Message],
    channels: Channels,
    calibration: Calibration,
    estimate: TextIO,
    reference: TextIO,
    *,
    velocity=None,
    stationary_s=None,
    max_gap_s=0.1,
    calibration_mode="config",
    graph=None,
) -> dict:
    if calibration_mode not in CALIBRATION_MODES:
        raise ValueError(f"Unknown calibration mode: {calibration_mode}")
    if calibration_mode in ("kalibr", "kalibr-gyro-rest") and calibration.kalibr is None:
        raise ValueError("Selected calibration mode requires Kalibr matrices")
    if calibration_mode in ("legacy", "kalibr-gyro-rest") and stationary_s is None:
        raise ValueError(f"{calibration_mode} requires --stationary")
    if calibration_mode == "legacy":
        # Reproduce the original baseline: keep the mount and g only.
        calibration = Calibration(calibration.device_T_imu, g=calibration.g)
    if calibration_mode == "config" and calibration.kalibr is not None:
        calibration_mode = "kalibr"
    intrinsics = calibration.kalibr
    if intrinsics and (channels.imu != intrinsics.rostopic or channels.gyro_degrees):
        raise ValueError(f"Kalibr requires {intrinsics.rostopic} in m/s² and rad/s")
    truth = Reference(channels)
    model = None
    start = last_ref = None
    refs = 0
    before_start = 0
    trace = [] if graph is not None else None
    field = graph.field if graph is not None else None
    magnetic = []
    first_imu = True
    for msg in messages:
        t = msg.time_ns
        if field is not None:
            if msg.topic == field.topic:
                if msg.data.header.frame_id != field.metadata["mag_frame"]:
                    raise ValueError("Magnetometer frame differs from training")
                magnetic.append((t, magnitude(msg)))
                continue
            if first_imu and msg.topic == channels.imu:
                field.check_first_imu(msg)
                first_imu = False
            if model is None and msg.topic == (channels.map_to_start or channels.start_to_device):
                if msg.data.header.frame_id != field.metadata["map_frame"]:
                    raise ValueError("Map frame differs from training")
        if msg.topic == channels.imu:
            if model is None:
                before_start += 1
                continue
            pose = model.step(imu_sample(msg, degrees=channels.gyro_degrees), trace=trace)
            # Keep initialization and the stationary window identical. Moving
            # poses in a graph are emitted only after batch optimization.
            if t > start and not trace:
                write_tum(estimate, t, pose)
            continue

        pose = truth.observe(msg)
        if pose is None:
            continue
        if last_ref is not None and t <= last_ref:
            raise ValueError("Reference timestamps must increase strictly")
        last_ref = t
        write_tum(reference, t, pose)
        refs += 1
        if model is None:
            start = t
            model = DeadReckoner(
                t,
                pose,
                calibration,
                velocity=velocity,
                stationary_s=stationary_s,
                max_gap_s=max_gap_s,
                estimate_gyro_bias=calibration_mode == "kalibr-gyro-rest",
            )
            write_tum(estimate, t, pose)

    if model is None:
        raise ValueError("No map-frame initial pose. Check both reference topics with inspect")
    if model.samples == 0 or model.time_ns == start:
        raise ValueError(f"No usable IMU interval after initial pose on {channels.imu}")
    if model.rest_end is not None:
        raise ValueError("Trial ended before the confirmed stationary interval elapsed")
    mount = calibration.device_T_imu
    report = {
        "motion": "imu_only" if graph is None else "factor_graph",
        "topics": asdict(channels),
        "gyro_input": "deg/s" if channels.gyro_degrees else "rad/s",
        "device_T_imu": {"xyz_m": mount.p.tolist(), "xyzw": mount.r.as_quat().tolist()},
        "g": calibration.g,
        "start_ns": start,
        "stop_ns": model.time_ns,
        "duration_s": (model.time_ns - start) * 1e-9,
        "max_dt_s": model.max_dt,
        "imu_count": model.samples,
        "skipped_imu_before_initial_pose": before_start,
        "reference_count": refs,
        "rest_samples": model.rest_count,
        "confirmed_rest_s": stationary_s,
        "calibration_mode": calibration_mode,
        "bias_source": (
            "fixed_accel_rest_gyro"
            if calibration_mode == "kalibr-gyro-rest"
            else "initial_rest"
            if stationary_s and not intrinsics
            else "fixed_config"
        ),
        "rest_check": model.rest_check,
        "kalibr": None
        if intrinsics is None
        else {
            k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in asdict(intrinsics).items()
        },
        "initial_velocity_m_s": [0.0, 0.0, 0.0]
        if velocity is None
        else np.asarray(velocity).tolist(),
        "estimated_or_supplied_accel_bias": model.ba.tolist(),
        "estimated_or_supplied_gyro_bias": model.bg.tolist(),
    }
    if graph is not None:
        poses, report["graph"] = graph.smooth(trace, model, magnetic)
        for interval, pose in zip(trace, poses, strict=True):
            write_tum(estimate, interval.end_ns, pose)
    return report


def run_baseline(dataset, run, output, channels, calibration, **options):
    """Stream inertial dead reckoning without loading GTSAM."""
    return _run_trial(dataset, run, output, channels, calibration, graph=None, **options)


def run_factor_graph(dataset, run, output, channels, calibration, *, graph, **options):
    """Run a batch smoother on the selected raw prefix with the baseline's I/O."""
    if graph is None:
        raise ValueError("Specify a FactorGraph with a map or an explicit IMU-only control")
    return _run_trial(dataset, run, output, channels, calibration, graph=graph, **options)


def _run_trial(
    dataset,
    run,
    output: Path,
    channels: Channels,
    calibration: Calibration,
    *,
    graph,
    duration_s=None,
    clock="header",
    velocity=None,
    stationary_s=None,
    max_gap_s=0.1,
    evaluation_options: dict | None = None,
    calibration_mode="config",
):
    """Only publish completed trajectories. Failed reads leave no partial TUM files."""
    name = dataset.resolve(run)
    mag_topic = None
    topics = channels.topics
    if graph is not None and graph.field is not None:
        if clock != "header":
            raise ValueError("A magnetic map requires --clock header")
        graph.field.check_trial(name, channels)
        mag_topic = graph.field.topic
        topics.add(mag_topic)
    if evaluation_options is None and any(
        (output / name).exists() for name in ("metrics.json", "rpe.csv", "figure.png")
    ):
        raise ValueError(
            "This output already contains scores. Choose a new directory or --evaluate"
        )
    with staging_directory(output) as staging:
        messages = dataset.messages(name, topics, duration_s=duration_s)
        if clock == "header":
            messages = header_messages(messages, channels, mag_topic=mag_topic)
        elif clock != "bag":
            raise ValueError("Expected clock bag or header")
        with (
            (staging / "estimate.tum").open("w", encoding="ascii") as est,
            (staging / "reference.tum").open("w", encoding="ascii") as ref,
        ):
            report = propagate(
                messages,
                channels,
                calibration,
                est,
                ref,
                velocity=velocity,
                stationary_s=stationary_s,
                max_gap_s=max_gap_s,
                calibration_mode=calibration_mode,
                graph=graph,
            )
        report.update(clock=clock, bag=name, requested_duration_s=duration_s, max_gap_s=max_gap_s)
        (staging / "run.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if evaluation_options is not None:
            from .evaluation import evaluate

            report["evaluation"] = evaluate(
                staging / "reference.tum", staging / "estimate.tum", staging, **evaluation_options
            )
        for path in list(staging.iterdir()):
            path.replace(output / path.name)
    return report
