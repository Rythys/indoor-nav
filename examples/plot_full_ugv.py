"""Plot map overlap and absolute 3-D error on complete Talbot trials."""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.spatial import cKDTree
from evo.core.sync import matching_time_indices

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path("results/ugv_real/full") / sys.argv[1]
ids = sys.argv[2:]
assert len(ids) == len(set(ids)) == 3
styles = {
    "imu": ("#b84810", "-", "IMU"),
    "raw": ("#7854ad", "--", "Граф, исходные данные"),
    "corrected": ("#007c76", "-", "Граф, калибровка B1"),
}
fig, axes = plt.subplots(2, 3, figsize=(10, 4.65))
for col, test in enumerate(ids):
    folder = root / test
    s = json.loads((folder / "summary.json").read_text())
    train = s["train"]
    field = json.loads((root / f"map_{train}_corrected.json").read_text())
    xy = np.array(field["cells"])[:, :2]
    ref = np.loadtxt(folder / "imu/reference.tum")
    t = ref[:, 0] - ref[0, 0]
    assert len(ref) == s["reference_count"]
    distances = cKDTree(xy).query(ref[:, 1:3], k=2)[0]
    h = s["bandwidth_m"]
    ok = (distances[:, 0] <= 3 * h) & (distances[:, 1] <= 5 * h)
    assert ok.sum() == s["covered_count"]
    path, error = axes[:, col]
    origin = ref[0, 1:3]
    pts = ref[:, 1:3] - origin
    center = (pts.min(0) + pts.max(0)) / 2
    radius = max(2, np.ptp(pts[:, 1]) * .6, np.ptp(pts[:, 0]) * .39)
    path.scatter(*(xy - origin).T, s=22, color="#a2b9d1", linewidth=0)
    gaps = np.flatnonzero(np.diff(t) > .1) + 1
    path.plot(*np.insert(pts, gaps, np.nan, axis=0).T, color="#152d45", lw=1.8)
    path.plot(0, 0, "o", color="#152d45", ms=5)
    path.set(xlim=center[0] + np.array([-1.55, 1.55]) * radius,
             ylim=center[1] + np.array([-1, 1]) * radius, aspect="equal")
    path.set_title(f"№ {test}   /   карта № {train}", weight="bold", fontsize=12)
    for mode, (color, ls, _) in styles.items():
        result = s[mode]
        if "error" in result or (mode != "imu" and not result["magnetic_factors"]):
            continue
        estimate = np.loadtxt(folder / mode / "estimate.tum")
        i, j = matching_time_indices(ref[:, 0], estimate[:, 0], .01)
        err = np.full(len(t), np.nan)
        err[i] = np.linalg.norm(ref[i, 1:4] - estimate[j, 1:4], axis=1)
        assert np.isclose(np.sqrt(np.nanmean(err**2)), result["ape_m"]["rmse"])
        error.plot(np.insert(t, gaps, np.nan), np.insert(err, gaps, np.nan),
                   color=color, ls=ls, lw=1.7)
    error.set(xlim=(0, t[-1]), ylim=(0, None))
    for ax, label in [(path, "ΔX, м"), (error, "Время, с")]:
        ax.set_xlabel(label, labelpad=0)
        ax.grid(alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
axes[0, 0].set_ylabel("ΔY, м")
axes[1, 0].set_ylabel("Ошибка 3D, м")
handles = [Line2D([], [], color="#a2b9d1", lw=5, label="Карта"),
           Line2D([], [], color="#152d45", marker="o", label="Tango")]
handles.extend(
    Line2D([], [], color=color, ls=style, label=label)
    for color, style, label in styles.values()
)
fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, columnspacing=1.4)
fig.tight_layout(rect=(0, 0, 1, .93), pad=.5, h_pad=.7)
output = Path("output/pdf/trajectories.png")
output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output, dpi=240)
