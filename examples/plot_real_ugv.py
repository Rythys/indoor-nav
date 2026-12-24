"""Compare Talbot test trajectories, with identical time grids and no alignment."""

import sys
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path("results/ugv_real")


def cells(i):
    return np.asarray(json.loads((root / f"map_{i}_corrected.json").read_text())["cells"])[:, :2]


trees = {k: cKDTree(cells(k)) for k in (47, 48)}
rows = []
for path in Path("data/survey").glob("*_8.json"):
    i = int(path.stem.split("_")[0])
    x, y = json.loads(path.read_text())[0][1:]
    for k, tree in trees.items():
        d1, d2 = tree.query([x, y], k=2)[0]
        rows.append((i, k, x, y, d1, d2, int(d1 <= 0.75 and d2 <= 1.25)))
with (root / "candidates.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["test", "train", "start_x", "start_y", "nearest_m", "second_m", "supported"])
    w.writerows(sorted(rows, key=lambda a: a[4]))
print([(i, k, round(float(d), 3)) for i, k, x, y, d, _, ok in rows if ok])
dirs = [root / name for name in sys.argv[1:]] or [
    root / str(i) for i in [57, 58, 54, 45] if (root / str(i) / "summary.json").exists()
]
if not dirs:
    raise SystemExit
colors = dict(imu="#c35118", raw="#8e5bb5", corrected="#007d84")
labels = dict(imu="IMU", raw="Граф без калибровки B1", corrected="Граф с калибровкой B1")
fig, axes = plt.subplots(len(dirs), 2, figsize=(11, 3.8 * len(dirs) + 1), squeeze=False)
for (ax, err), d in zip(axes, dirs):
    s = json.loads((d / "summary.json").read_text())
    ref = np.loadtxt(d / "imu/reference.tum")
    xy = cells(s["train"])
    x0 = ref[0, 1:3]
    ax.scatter(*(xy - x0).T, s=11, c="#aabbd0", zorder=1)
    ax.plot(*(ref[:, 1:3] - x0).T, color="#192c48", lw=2.6, zorder=3)
    allxy = [ref[:, 1:3] - x0]
    for name in colors:
        if "error" in s.get(name, {"error": None}) or (
            name != "imu" and not s[name]["magnetic_factors"]
        ):
            continue
        est = np.loadtxt(d / name / "estimate.tum")
        if name == "imu":
            grid = est[:, 0]
            pairs = np.loadtxt(d / name / "rpe.csv", delimiter=",", skiprows=1)[:, :4]
        else:
            assert np.array_equal(grid, est[:, 0])
            assert np.array_equal(
                pairs, np.loadtxt(d / name / "rpe.csv", delimiter=",", skiprows=1)[:, :4]
            )
            assert (d / name / "reference.tum").read_bytes() == (
                d / "imu/reference.tum"
            ).read_bytes()
        allxy.append(est[:, 1:3] - x0)
        style = dict(c=colors[name], ls="--" if name == "raw" else "-", lw=1.6)
        ax.plot(*allxy[-1].T, **style, zorder=4)
        ids = cKDTree(est[:, 0, None]).query(ref[:, 0, None])[1]
        valid = np.abs(est[ids, 0] - ref[:, 0]) <= 0.01
        errors = np.linalg.norm(est[ids, 1:4] - ref[:, 1:4], axis=1)
        errors[~valid] = np.nan
        assert np.isclose(np.sqrt(np.nanmean(errors**2)), s[name]["ape_m"]["rmse"], atol=1e-5)
        err.plot(ref[:, 0] - ref[0, 0], errors, **style)
    pts = np.vstack(allxy)
    radius = max(1.0, np.ptp(pts, axis=0).max() * 0.65)
    center = (pts.min(0) + pts.max(0)) / 2
    ax.set(
        xlim=center[0] + np.array([-1, 1]) * radius * 1.35,
        ylim=center[1] + np.array([-1, 1]) * radius,
        xlabel="ΔX, м",
        ylabel="ΔY, м",
        aspect="equal",
    )
    ax.set_title(
        f"Проезд № {s['test']}   ·   карта № {s['train']}   ·   h = {s.get('bandwidth_m', 0.25):g} м",
        loc="left",
        weight="bold",
    )
    err.set(xlabel="Время от старта, с", ylabel="Ошибка положения, м", ylim=(0, None))
    err.set_title("Расстояние до эталона Tango в 3D", loc="left", weight="bold")
    for axis in (ax, err):
        axis.grid(alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
handles = [
    Line2D([], [], color="#aabbd0", marker="o", ls="", label="Карта"),
    Line2D([], [], color="#192c48", label="Tango"),
]
handles += [
    Line2D([], [], color=c, label=labels[n], ls="--" if n == "raw" else "-")
    for n, c in colors.items()
]
fig.legend(handles=handles, ncol=5, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 0.992))
fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / fig.get_figheight()), pad=1.5)
fig.savefig(root / ("examples.png" if sys.argv[1:] else "comparison.png"), dpi=165)
