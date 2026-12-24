"""Audit matched samples and write the full table, including rejected trials."""

from pathlib import Path
import csv
import json
import sys
import numpy as np

root = Path("results/ugv_real")
if "--full" in sys.argv:
    root = root / "full"
rows = []
for path in sorted(root.rglob("summary.json")):
    s = json.loads(path.read_text())
    folder = path.parent
    if "imu" not in s or "error" in s["imu"]:
        if "--full" in sys.argv:
            reason = s.get("rejection") or s.get("imu", {}).get("error") or "incomplete"
            rows.append([str(folder.relative_to(root)), s["train"], s["test"], s["duration_s"],
                         s["bandwidth_m"], s["initial_margin_m"], s["mag_sigma_ut"],
                         s["reference_coverage"], "all", reason] + [""] * 10)
        print("No IMU baseline", folder)
        continue
    base = folder / "imu"
    estimate_s = json.loads((base / "run.json").read_text())["duration_s"]
    if estimate_s - s["duration_s"] > 1:
        print(f"{folder}: Tango spans {s['duration_s']:.2f} s of {estimate_s:.2f} s")
    for mode in ("imu", "raw", "corrected"):
        result = s.get(mode, {})
        if not result:
            print("Incomplete", folder, mode)
            continue
        row = [
            str(folder.relative_to(root)),
            s["train"],
            s["test"],
            s["duration_s"],
            s.get("bandwidth_m", 0.25),
            s.get("initial_margin_m", 0),
            s.get("mag_sigma_ut", 1),
            s["reference_coverage"],
            mode,
        ]
        if "error" in result:
            rows.append(row + [result["error"]] + [""] * 8 + [estimate_s, ""])
            continue
        d = folder / mode
        if "--full" in sys.argv:
            assert json.loads((d / "run.json").read_text())["requested_duration_s"] is None
        assert (d / "reference.tum").read_bytes() == (base / "reference.tum").read_bytes()
        assert np.array_equal(
            np.loadtxt(d / "estimate.tum", usecols=0), np.loadtxt(base / "estimate.tum", usecols=0)
        )

        def endpoints(q):
            return np.loadtxt(q / "rpe.csv", skiprows=1, delimiter=",", usecols=(0, 1, 2, 3))

        assert np.array_equal(endpoints(d), endpoints(base))
        assert result["ape_m"]["count"] == s["imu"]["ape_m"]["count"]
        status = "ok"
        if mode != "imu":
            g = json.loads((d / "run.json").read_text())["graph"]
            assert bool(g["map"]["correction_B1"]) == (mode == "corrected")
            if g["iteration_limit_reached"]:
                status = "iteration_limit"
            if g["magnetic_factors"] == 0:
                status = "no_factors"
        rows.append(
            row
            + [
                status,
                result["magnetic_factors"],
                result["selected"],
                result["iterations"],
                result["ape_m"]["count"],
                result["ape_m"]["rmse"],
                result["rpe_m"]["count"],
                result["rpe_m"]["rmse"],
                result["ape_m"]["p95"],
                estimate_s,
                result["ape_m"]["mean"],
            ]
        )
with (root / "metrics.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        "directory train test duration_s bandwidth_m initial_margin_m sigma_uT tango_coverage "
        "mode status magnetic_factors selected iterations ape_count ape_rmse_m rpe_1s_count "
        "rpe_1s_rmse_m ape_p95_m estimate_duration_s ape_mean_m".split()
    )
    w.writerows(rows)
for r in rows:
    if r[8] == "imu":
        continue
    print(r[0], r[8], r[9][:10], r[10], r[12], *[round(v, 3) if v else "-" for v in (r[14], r[16])])
