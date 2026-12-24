"""Reproducible three-trial synthetic check. No network or real robot data."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from make_demo import make_demo

from indoor_nav.dataset import Dataset
from indoor_nav.magpie import Channels
from indoor_nav.motion import Calibration
from indoor_nav.output import staging_directory
from indoor_nav.pipeline import run_baseline

ROOT = Path(__file__).resolve().parents[1]
ROUTES = {"left": 90, "straight": 0, "right": -90}


def main():
    output = ROOT / "results" / "synthetic"
    config = json.loads((ROOT / "configs" / "demo.json").read_text(encoding="utf-8"))
    archive = output / "trials.zip"
    with staging_directory(output) as temp:
        with ZipFile(temp / archive.name, "w", ZIP_DEFLATED) as z:
            for i, angle in enumerate(ROUTES.values(), start=1):
                bag = temp / f"magpie2Dataset_{i}.bag"
                make_demo(bag, turn_deg=angle, seed=41 + i)
                z.write(bag, f"Synthetic/{bag.name}")
                bag.unlink()
        (temp / archive.name).replace(archive)

    scores = []
    with Dataset(archive) as dataset:
        for i, route in enumerate(ROUTES, start=1):
            # Both modes know v0=0. Only the first uses the verified initial stop
            # to calibrate biases and hold the pose fixed for the first second.
            for mode, init in (("rest", {"stationary_s": 1.0}), ("raw", {"velocity": [0, 0, 0]})):
                report = run_baseline(
                    dataset,
                    i,
                    output / route / mode,
                    Channels(),
                    Calibration.from_dict(**config),
                    evaluation_options={},
                    **init,
                )
                score = report["evaluation"]
                scores.append(
                    {
                        "route": route,
                        "mode": mode,
                        "duration_s": report["duration_s"],
                        "ape_rmse_m": score["ape_m"]["rmse"],
                        "rpe_1s_rmse_m": score["rpe_m"]["rmse"],
                    }
                )
    summary = json.dumps(scores, allow_nan=False, indent=2)
    (output / "summary.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
