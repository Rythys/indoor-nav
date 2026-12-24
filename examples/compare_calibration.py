"""Compare B1 calibration modes on a single bag with a confirmed initial stop."""

import argparse
import json
from pathlib import Path

from indoor_nav.dataset import Dataset
from indoor_nav.evaluation import evaluate_many
from indoor_nav.magpie import Channels
from indoor_nav.motion import Calibration
from indoor_nav.pipeline import run_baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stationary", type=float, required=True)
    parser.add_argument("--calibration", type=Path, default=Path("configs/talbot_b1_approx.json"))
    args = parser.parse_args()
    cal = Calibration.from_dict(**json.loads(args.calibration.read_text(encoding="utf-8-sig")))
    estimates = {}
    reference = None
    for mode in ("legacy", "kalibr", "kalibr-gyro-rest"):
        dest = args.output / "runs" / mode
        with Dataset(args.source) as ds:
            run_baseline(
                ds,
                None,
                dest,
                Channels(),
                cal,
                clock="header",
                stationary_s=args.stationary,
                calibration_mode=mode,
            )
        current = dest / "reference.tum"
        if reference is not None and current.read_bytes() != reference.read_bytes():
            raise ValueError("Reference trajectories differ")
        reference = current
        estimates[mode] = dest / "estimate.tum"
    scores = evaluate_many(
        reference, estimates, args.output, delta_s=1.0, tolerance_s=0.01, max_ref_gap_s=0.1
    )
    (args.output / "comparison.json").write_text(
        json.dumps(scores, indent=2, allow_nan=False), encoding="utf-8"
    )
    for name, result in scores.items():
        print(name, "APE", result["ape_m"], "RPE", result["rpe_m"])


if __name__ == "__main__":
    main()
