"""Command-line entrypoint. The same operations are available through the Python API."""

import argparse
import json
import os
import sys
from pathlib import Path
from zipfile import BadZipFile

from rosbags.rosbag1 import ReaderError

from .archive import DEFAULT_URL
from .dataset import Dataset, inspect_topics
from .magpie import Channels
from .motion import Calibration
from .pipeline import CALIBRATION_MODES, run_baseline, run_factor_graph
from .rosbag import extract


def _parser():
    parser = argparse.ArgumentParser(prog="indoor-nav")
    commands = parser.add_subparsers(dest="command", required=True)
    source = argparse.ArgumentParser(add_help=False)
    inputs = source.add_mutually_exclusive_group()
    inputs.add_argument("--source", help="Bag, directory, ZIP, URL or '-' for URL on stdin")
    inputs.add_argument("--browser", action="store_true", help="Get Robot_Dataset URL via browser")
    catalog = commands.add_parser("list", parents=[source], help="List bags without reading them")
    catalog.add_argument("--all", action="store_true", help="Include YAML and calibrations")
    selection = argparse.ArgumentParser(parents=[source], add_help=False)
    selection.add_argument("--run", help="Trial number, filename or full path in the archive")
    selection.add_argument(
        "--seconds", type=float, help="Limit duration in bag time before decoding"
    )
    inspect = commands.add_parser(
        "inspect", parents=[selection], help="Topic types, counts and rates"
    )
    inspect.add_argument(
        "--headers",
        nargs="+",
        metavar="TOPIC",
        help="Decode only these topics to compare sensor and bag timestamps",
    )
    slim = commands.add_parser(
        "extract", parents=[selection], help="Cache selected topics to a small bag"
    )
    for cmd in (inspect, slim):
        cmd.add_argument("--start", type=float, default=0.0, help="Seconds after first bag message")
    slim.add_argument("--topics", nargs="+", required=True)
    slim.add_argument("--output", type=Path, required=True)

    sensors = argparse.ArgumentParser(add_help=False)
    sensors.add_argument("--imu", default=Channels.imu)
    sensors.add_argument("--gyro-unit", choices=("auto", "rad/s", "deg/s"), default="auto")
    sensors.add_argument("--pose-topic", default=Channels.start_to_device)
    origin = sensors.add_mutually_exclusive_group()
    origin.add_argument("--map-topic", default=Channels.map_to_start)
    origin.add_argument(
        "--absolute-pose", action="store_true", help="Pose topic already in map frame"
    )
    train = commands.add_parser(
        "build-map",
        parents=[source, sensors],
        help="Build a field magnitude map from training bags",
    )
    train.add_argument("--run", action="append", help="Repeat to combine training runs")
    train.add_argument("--mag", default="/mag_chatter_B1", help="MagneticField in microtesla")
    train.add_argument("--cell", type=float, default=0.1, help="Cell size in meters")
    train.add_argument("--max-ref-gap", type=float, default=0.1)
    train.add_argument("--output", type=Path, required=True, help="Map JSON file")

    base = argparse.ArgumentParser(parents=[selection, sensors], add_help=False)
    base.add_argument("--output", type=Path, required=True, help="Directory for this trial")
    base.add_argument("--calibration", type=Path, required=True, help="JSON with device_T_imu")
    base.add_argument(
        "--calibration-mode",
        choices=CALIBRATION_MODES,
        default="config",
        help="config: use JSON defaults; kalibr: fixed biases; kalibr-gyro-rest: "
        "update gyro bias only; legacy: no matrices, estimate both biases at rest",
    )
    base.add_argument("--clock", choices=("bag", "header"), default="header")
    initial = base.add_mutually_exclusive_group(required=True)
    initial.add_argument(
        "--velocity",
        nargs=3,
        type=float,
        metavar=("VX", "VY", "VZ"),
        help="Known initial IMU velocity in map frame (m/s)",
    )
    initial.add_argument(
        "--stationary",
        type=float,
        metavar="S",
        help="Externally confirmed initial stop duration from first map pose",
    )
    base.add_argument("--max-gap", type=float, default=0.1, help="Maximum IMU gap (seconds)")
    base.add_argument("--evaluate", action="store_true", help="Run evo after writing the poses")
    score = commands.add_parser(
        "evaluate", help="Evaluate existing TUM files without reading a bag"
    )
    score.add_argument("reference", type=Path)
    score.add_argument("estimate", type=Path)
    score.add_argument("--output", required=True, type=Path)
    for cmd in (score, base):
        cmd.add_argument(
            "--max-ref-gap", type=float, help="Exclude RPE pairs spanning longer reference gaps (s)"
        )
        cmd.add_argument("--delta", type=float, default=1.0, help="RPE interval in seconds")
        cmd.add_argument(
            "--tolerance", type=float, default=0.05, help="Timestamp tolerance in seconds"
        )
    commands.add_parser("baseline", parents=[base], help="Compute IMU dead reckoning")
    graph = commands.add_parser("graph", parents=[base], help="Smooth a trial with GTSAM")
    factors = graph.add_mutually_exclusive_group(required=True)
    factors.add_argument("--map", type=Path, help="Training map JSON from build-map")
    factors.add_argument("--imu-only", action="store_true", help="Control without field factors")
    graph.add_argument("--bandwidth", type=float, default=0.25, help="Kernel bandwidth in meters")
    graph.add_argument("--mag-sigma", type=float, default=1.0, help="Field sigma in microtesla")
    graph.add_argument("--mag-interval", type=float, default=0.1, help="Min factor spacing (s)")
    graph.add_argument("--max-mag-gap", type=float, default=0.05, help="Max interpolation gap (s)")
    graph.add_argument("--max-iterations", type=int, default=100)
    return parser


def default_source(run):
    """Prefer a complete local Talbot bag. Never silently substitute a filtered bag."""
    if str(run).isdigit():
        path = Path("data") / f"magpie2Dataset_{run}.bag"
        if path.is_file():
            return path
    return os.environ.get("MAGPIE2_URL") or DEFAULT_URL


def _run(args):
    if args.command == "evaluate":
        from .evaluation import evaluate

        return evaluate(
            args.reference,
            args.estimate,
            args.output,
            max_ref_gap_s=args.max_ref_gap,
            delta_s=args.delta,
            tolerance_s=args.tolerance,
        )
    if args.command in ("baseline", "graph"):
        config = json.loads(args.calibration.read_text(encoding="utf-8-sig"))
        calibration = Calibration.from_dict(**config)
    if args.command in ("baseline", "graph", "build-map"):
        channels = Channels(
            args.imu,
            None if args.absolute_pose else args.map_topic,
            args.pose_topic,
            args.gyro_unit,
        )
    source = args.source
    if args.browser:
        from .illinois import robot_url

        source = robot_url()
    elif source == "-":
        source = sys.stdin.readline().strip()
        if not source.startswith("https://"):
            raise ValueError("Expected HTTPS download URL on stdin")
    elif source is None:
        run = getattr(args, "run", None)
        if args.command == "build-map" and run:
            run = run[0] if len(run) == 1 else None
        source = default_source(run)
    with Dataset(source) as dataset:
        if args.command == "list":
            print("compressed_bytes\tsize_bytes\tname")
            for name in dataset.names if args.all else dataset.bags():
                print(*dataset.sizes(name), name, sep="\t")
            return
        if args.command == "inspect":
            messages = dataset.messages(
                args.run,
                set(args.headers) if args.headers else None,
                start_s=args.start,
                duration_s=args.seconds,
                decode=bool(args.headers),
            )
            return inspect_topics(messages)
        if args.command == "extract":
            with dataset.open(dataset.resolve(args.run)) as stream:
                count = extract(
                    stream,
                    args.output,
                    set(args.topics),
                    start_s=args.start,
                    duration_s=args.seconds,
                )
            return {"output": str(args.output), "messages": count}
        if args.command == "build-map":
            from .magnetic import build_map

            field = build_map(
                dataset,
                args.run or [None],
                channels,
                mag_topic=args.mag,
                cell_m=args.cell,
                max_ref_gap_s=args.max_ref_gap,
            )
            field.save(args.output)
            return field.metadata
        runner, options = run_baseline, {}
        if args.command == "graph":
            from .factor_graph import FactorGraph
            from .magnetic import MagneticMap

            runner = run_factor_graph
            options["graph"] = FactorGraph(
                None if args.imu_only else MagneticMap.load(args.map),
                bandwidth_m=args.bandwidth,
                mag_sigma_ut=args.mag_sigma,
                mag_interval_s=args.mag_interval,
                max_mag_gap_s=args.max_mag_gap,
                max_iterations=args.max_iterations,
            )
        return runner(
            dataset,
            args.run,
            args.output,
            channels,
            calibration,
            velocity=args.velocity,
            clock=args.clock,
            stationary_s=args.stationary,
            calibration_mode=args.calibration_mode,
            max_gap_s=args.max_gap,
            duration_s=args.seconds,
            evaluation_options={
                "delta_s": args.delta,
                "tolerance_s": args.tolerance,
                "max_ref_gap_s": args.max_ref_gap,
            }
            if args.evaluate
            else None,
            **options,
        )


def main():
    parser = _parser()
    args = parser.parse_args()
    try:
        result = _run(args)
        if result is not None:
            print(json.dumps(result, indent=2, allow_nan=False))
    except (ImportError, OSError, ValueError, KeyError, TypeError, BadZipFile, ReaderError) as exc:
        parser.error(str(exc))
