"""Build the README gallery from the scored Talbot and synthetic TUM trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np
from evo.core.metrics import APE, PoseRelation
from evo.core.sync import matching_time_indices
from evo.core.trajectory import PosePath3D

from indoor_nav.evaluation import _plot_modules, _read

STYLES = {
    "imu": ("IMU", "#d05b12", "-"),
    "baseline": ("IMU", "#d05b12", "-"),
    "raw": ("Граф без коррекции B1", "#7848bf", "--"),
    "corrected": ("Граф с коррекцией B1", "#008477", ":"),
    "graph": ("Граф GTSAM", "#008477", "--"),
}
INK = "#162e47"


def series(folder, methods, synthetic):
    """Match APE to the published scores and preserve the original evo RPE pairs."""
    runs = folder / "runs" if synthetic else folder
    source = runs / methods[0] / "reference.tum"
    ref = _read(source)
    rows = []
    ids = endpoints = None
    for key in methods:
        if source.read_bytes() != (runs / key / "reference.tum").read_bytes():
            raise ValueError(f"Different references in {folder}")
        est = _read(runs / key / "estimate.tum")
        scores = folder / key
        meta = json.loads((scores / "metrics.json").read_text())
        if meta["alignment"] != "none" or meta["delta_s"] != 1 or meta["max_ref_gap_s"] != 0.1:
            raise ValueError(f"Unexpected scoring settings in {scores}")
        i, j = matching_time_indices(ref.timestamps, est.timestamps, meta["tolerance_s"])
        pairs = np.loadtxt(scores / "rpe.csv", delimiter=",", skiprows=1)
        if rows:
            np.testing.assert_array_equal(i, ids)
            np.testing.assert_array_equal(pairs[:, :4], endpoints)
        else:
            ids, endpoints = i, pairs[:, :4]
        est.reduce_to_ids(j)
        rows.append((key, est, pairs[:, 4], meta))
    ref.reduce_to_ids(ids)
    curves = []
    for key, est, rpe, meta in rows:
        metric = APE(PoseRelation.translation_part)
        metric.process_data((ref, est))
        for name, errors in (("ape_m", metric.error), ("rpe_m", rpe)):
            if len(errors) != meta[name]["count"]:
                raise ValueError(f"Different sample count for {key}")
            np.testing.assert_allclose(np.sqrt(np.mean(errors**2)), meta[name]["rmse"], atol=1e-8)
        curves.append((key, est, metric.error, rpe, meta))
    return ref, endpoints[:, 1], curves


def draw(folder, methods, title, output, synthetic=False):
    ref, end, curves = series(folder, methods, synthetic)
    plot, plt = _plot_modules()
    from matplotlib.lines import Line2D

    t = ref.timestamps - ref.timestamps[0]
    end = end - ref.timestamps[0]
    xyz = ref.positions_xyz
    origin = xyz[0]
    breaks = np.flatnonzero(np.diff(t) > 0.1) + 1
    fig = plt.figure(figsize=(12, 7), facecolor="white", layout="none")
    grid = fig.add_gridspec(
        3,
        2,
        left=0.075,
        right=0.978,
        top=0.82,
        bottom=0.10,
        wspace=0.23,
        hspace=0.58,
        width_ratios=(0.9, 1.45),
    )
    xy = plot.prepare_axis(fig, plot.PlotMode.xy, subplot_arg=grid[:2, 0])
    axes = [fig.add_subplot(grid[k, 1]) for k in range(3)]
    reference = "Эталон" if synthetic else "Tango"
    fig.text(0.035, 0.938, title, fontsize=19, weight="bold", color=INK)
    handles = []

    def path(trajectory, label, color, style):
        points = trajectory.positions_xyz
        handles.append(Line2D([], [], lw=2.8, color=color, ls=style, label=label))
        for part in np.split(np.arange(len(points)), breaks):
            poses = PosePath3D(
                positions_xyz=points[part] - origin,
                orientations_quat_wxyz=trajectory.orientations_quat_wxyz[part],
            )
            plot.traj(xy, plot.PlotMode.xy, poses, style, color=color)
            xy.lines[-1].set_linewidth(2.6 if style == "-" else 2.2)
        xy.scatter(*((points[-1] - origin)[:2]), s=32, color=color, zorder=5)

    path(ref, reference, INK, "-")
    table = fig.add_subplot(grid[2, 0])
    table.axis("off")
    for x, label in ((0, "RMSE, м"), (0.73, "APE"), (0.99, "RPE")):
        table.text(x, 0.92, label, ha="right" if x else "left", color=INK, weight="bold")
    for index, (key, est, ape, rpe, meta) in enumerate(curves):
        label, color, style = STYLES[key]
        path(est, label, color, style)
        points = est.positions_xyz
        y = 0.63 - index * 0.28
        table.text(0, y, label, color=color, fontsize=11, weight="bold")
        for x, field in ((0.73, "ape_m"), (0.99, "rpe_m")):
            value = format(meta[field]["rmse"], ".3f").replace(".", ",")
            table.text(x, y, value, ha="right", color=INK, fontsize=12)
        for ax, times, err in zip(axes, [t, end, t], [ape, rpe, points[:, 2] - xyz[:, 2]]):
            gaps = np.flatnonzero(np.diff(times) > 0.1) + 1
            plt.sca(ax)
            plot.error_array(
                ax,
                np.insert(err, gaps, np.nan),
                x_array=np.insert(times, gaps, np.nan),
                color=color,
                name=label,
                linestyle=style,
            )
            ax.lines[-1].set_linewidth(2.35 if style == "-" else 2.1)
            ax.get_legend().remove()
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.025, 0.925),
        ncol=len(handles),
        frameon=False,
        fontsize=12,
    )
    xy.scatter(0, 0, s=70, facecolor="white", edgecolor=INK, linewidth=2, zorder=6)
    xy.set(xlabel="X от старта, м", ylabel="Y от старта, м", aspect="equal", adjustable="datalim")
    xy.margins(0.08)
    for ax, caption in zip(
        [xy, *axes],
        [
            "Траектория на плане",
            "APE  ·  ошибка положения, м",
            "RPE  ·  ошибка перемещения за 1 с, м",
            "Ошибка по высоте  ·  оценка − эталон, м",
        ],
    ):
        ax.set_facecolor("white")
        ax.set_title(caption, loc="left", fontsize=13, weight="bold", color=INK, pad=8)
        ax.tick_params(labelsize=10, colors="#435972", pad=3)
        ax.grid(True, color="#dbe4ec", linewidth=0.7)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if ax is not xy:
            ax.set(xlim=(0, t[-1]), xlabel="", ylabel="")
            if ax is not axes[-1]:
                ax.set_ylim(bottom=0)
            else:
                ax.axhline(0, color=INK, alpha=0.45, lw=0.9)
                ax.set_xlabel("Время от первой позы, с")
    fig.savefig(output, dpi=155, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    out = Path("docs/evo")
    out.mkdir(exist_ok=True, parents=True)
    real = args.results / "ugv_real/full/margin_0.5/h_0.5/iterations_100"
    for run in ("12", "58", "96"):
        info = json.loads((real / run / "summary.json").read_text())
        title = f"Talbot UGV  № {run}    ·    карта № {info['train']}"
        draw(real / run, ("imu", "raw", "corrected"), title, out / f"talbot-{run}.png")
    for key, label in (
        ("left", "Поворот налево"),
        ("straight", "Прямой участок"),
        ("right", "Поворот направо"),
    ):
        draw(
            args.results / "graph/synthetic" / key,
            ("baseline", "graph"),
            f"Синтетический маршрут    ·    {label}",
            out / f"{key}.png",
            synthetic=True,
        )


if __name__ == "__main__":
    main()
