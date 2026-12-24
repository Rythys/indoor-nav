"""End-to-end magnetic localization on disjoint synthetic training and test runs."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from make_demo import make_demo

from indoor_nav.dataset import Dataset
from indoor_nav.evaluation import evaluate_many
from indoor_nav.factor_graph import FactorGraph
from indoor_nav.magnetic import MagneticMap, build_map
from indoor_nav.magpie import Channels
from indoor_nav.motion import Calibration
from indoor_nav.output import staging_directory
from indoor_nav.pipeline import run_baseline, run_factor_graph

ROOT = Path(__file__).resolve().parents[1]
ROUTES = {"left": 90, "straight": 0, "right": -90}


def make_archive(output):
    archive = output / "trials.zip"
    with staging_directory(output) as temp:
        with ZipFile(temp / archive.name, "w", ZIP_DEFLATED) as z:

            def add(name, **kwargs):
                path = temp / name
                make_demo(path, mag_noise_ut=0.02, **kwargs)
                z.write(path, name)
                path.unlink()

            for i, y in enumerate(np.linspace(-4, 4, 21)):
                add(f"train_{i}.bag", turn_deg=0, start_xy=(-1, y), speed_scale=1.4, seed=100 + i)
            for i, (name, turn) in enumerate(ROUTES.items()):
                add(f"{name}.bag", turn_deg=turn, seed=200 + i)
        (temp / archive.name).replace(archive)
    return archive


def compare(dataset, run, output, cal, graph, **initial):
    estimates = {}
    reference = None
    for name, runner, options in (
        ("baseline", run_baseline, {}),
        ("graph", run_factor_graph, {"graph": graph}),
    ):
        dest = output / "runs" / name
        report = runner(dataset, run, dest, Channels(), cal, **initial, **options)
        current = dest / "reference.tum"
        if reference is not None and current.read_bytes() != reference.read_bytes():
            raise ValueError("Reference trajectories differ")
        reference = current
        estimates[name] = dest / "estimate.tum"
    scores = evaluate_many(
        reference, estimates, output, tolerance_s=0.01, max_ref_gap_s=0.1, comparison_plot=True
    )
    scores["graph"]["magnetic_factors"] = report["graph"]["magnetic_factors"]
    scores["graph"]["mode"] = report["graph"]["mode"]
    return scores


def checkpoints(dataset, run, output, cal, graph):
    """Compare endpoints on the known 10 s demo clock, with no full-run warm start."""
    cuts = {}
    for pct in (25, 50, 75, 100):
        dest = output / "runs" if pct == 100 else output / "prefixes" / str(pct)
        if pct != 100:
            args = dict(velocity=[0, 0, 0], duration_s=10 * pct / 100)
            run_baseline(dataset, run, dest / "baseline", Channels(), cal, **args)
            run_factor_graph(dataset, run, dest / "graph", Channels(), cal, graph=graph, **args)
        ref = np.loadtxt(dest / "baseline" / "reference.tum")[-1]
        row = {"time_s": 10 * pct / 100}
        for method in ("baseline", "graph"):
            last = np.loadtxt(dest / method / "estimate.tum")[-1]
            if last[0] != ref[0]:
                raise ValueError("Synthetic endpoint timestamps differ")
            row[method] = dict(
                xyz_xyzw=last[1:].tolist(), error_m=float(np.linalg.norm(last[1:4] - ref[1:4]))
            )
        cuts[str(pct)] = row
    return cuts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", action="store_true", help="Also solve raw prefixes")
    args = parser.parse_args()
    output = ROOT / "results" / "graph" / "synthetic"
    cal = Calibration.from_dict(**json.loads((ROOT / "configs/demo.json").read_text()))
    summary, endpoints = {}, {}
    with Dataset(make_archive(output)) as ds:
        training = [name for name in ds.bags() if name.startswith("train_")]
        build_map(ds, training, Channels()).save(output / "map.json")
        graph = FactorGraph(MagneticMap.load(output / "map.json"), mag_sigma_ut=0.02)
        for route in ROUTES:
            # Both methods get v0=0 and the uncorrected demo IMU. No rest calibration.
            scores = compare(ds, route + ".bag", output / route, cal, graph, velocity=[0, 0, 0])
            summary[route] = scores
            if args.checkpoints:
                endpoints[route] = checkpoints(ds, route + ".bag", output / route, cal, graph)
            for name, method in scores.items():
                print(route, name, "APE", method["ape_m"]["rmse"], "RPE", method["rpe_m"]["rmse"])
    (output / "comparison.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if args.checkpoints:
        (output / "checkpoints.json").write_text(
            json.dumps(endpoints, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
