"""Offline evaluation of TUM poses in the original map frame."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from evo.core.metrics import APE, RPE, PoseRelation, StatisticsType
from evo.core.sync import matching_time_indices
from evo.core.trajectory import PosePath3D, PoseTrajectory3D
from evo.core.units import Unit
from evo.tools.file_interface import read_tum_trajectory_file


def _read(path: Path) -> PoseTrajectory3D:
    traj = read_tum_trajectory_file(path)
    if not np.isfinite(traj.timestamps).all() or np.any(np.diff(traj.timestamps) <= 0):
        raise ValueError(f"{path}: expected strictly increasing finite timestamps")
    norms = np.linalg.norm(traj.orientations_quat_wxyz, axis=1)
    if not np.isfinite(traj.positions_xyz).all() or not np.allclose(norms, 1, atol=1e-4):
        raise ValueError(f"{path}: expected finite positions and unit quaternions")
    return traj


def _stats(metric: APE | RPE) -> dict:
    errors = metric.error
    if not errors.size:
        return {"count": 0, "rmse": None, "mean": None, "p95": None}
    return {
        "count": int(errors.size),
        "rmse": metric.get_statistic(StatisticsType.rmse),
        "mean": metric.get_statistic(StatisticsType.mean),
        "p95": float(np.percentile(errors, 95)),
    }


def _plot_modules():
    import matplotlib as mpl

    # evo initializes its settings on first import. Keep CLI stdout valid JSON.
    with redirect_stdout(sys.stderr):
        from evo.tools.settings import SETTINGS

    # evo selects its backend at import. Avoid switching an active pyplot session.
    backend = SETTINGS.plot_backend
    try:
        SETTINGS.plot_backend = mpl.get_backend() if "matplotlib.pyplot" in sys.modules else "Agg"
        from evo.tools import plot
    finally:
        SETTINGS.plot_backend = backend
    import matplotlib.pyplot as plt

    return plot, plt


def _plot(path, ref, segments, methods):
    plot, plt = _plot_modules()
    fig = plt.figure(figsize=(12, 5.6), layout="constrained")
    try:
        grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.65))
        xy = plot.prepare_axis(fig, plot.PlotMode.xy, subplot_arg=grid[:, 0])
        colors = ("#254fad", "#c35818", "#734397", "#485a67")
        multiple = len(methods) > 1
        bounds = np.r_[0, np.flatnonzero(np.diff(segments)) + 1, ref.num_poses]

        def draw_path(traj, label, style, color):
            for start, stop in zip(bounds, bounds[1:]):
                part = PosePath3D(poses_se3=traj.poses_se3[start:stop])
                plot.traj(
                    xy,
                    plot.PlotMode.xy,
                    part,
                    style if part.num_poses > 1 else ".",
                    color=color,
                    label=label if start == 0 else "",
                )

        draw_path(ref, "Reference", "-", "#187968")
        t = ref.timestamps - ref.timestamps[0]
        absolute = fig.add_subplot(grid[0, 1])
        relative = fig.add_subplot(grid[1, 1], sharex=absolute)

        def draw_errors(ax, metric, ids, label, stats, color, name):
            xlabel = "Elapsed time (s)" if ax is relative else ""
            if not metric.error.size:
                ax.set(xlabel=xlabel, ylabel=f"{label} (m)", yticks=[])
                if not ax.texts:
                    ax.text(0.5, 0.5, "No matching pairs", ha="center", transform=ax.transAxes)
                return
            # error_array labels the active pyplot axes. Break lines only for display.
            plt.sca(ax)
            gaps = np.flatnonzero(np.diff(segments[ids])) + 1
            lengths = np.diff(np.r_[0, gaps, metric.error.size])
            plot.error_array(
                ax,
                np.insert(metric.error, gaps, np.nan),
                x_array=np.insert(t[ids], gaps, np.nan),
                name=f"{name if multiple else label}  (RMSE = {stats['rmse']:.3g} m)",
                color=color,
                xlabel=xlabel,
                ylabel=f"{label} (m)",
                title="3D translation error" if ax is absolute else "",
                marker="." if np.any(lengths == 1) else None,
            )

        for i, (name, est, ape, rpe, report) in enumerate(methods):
            color = colors[i % len(colors)]
            draw_path(est, name, ("--", "-.", ":")[i % 3], color)
            plot.add_start_end_markers(
                xy,
                plot.PlotMode.xy,
                est,
                start_color=color,
                end_color=color,
                end_symbol="X",
                traj_name=None if multiple else name.lower(),
            )
            draw_errors(absolute, ape, slice(None), "APE", report["ape_m"], color, name)
            draw_errors(
                relative,
                rpe,
                rpe.delta_ids,
                f"RPE at {rpe.delta:g} s",
                report["rpe_m"],
                color if multiple else "#a4451a",
                name,
            )
        xy.set(title="Map frame (no alignment)", aspect="equal", adjustable="datalim")
        xy.legend()
        fig.savefig(path, dpi=150)
    finally:
        plt.close(fig)


def evaluate(
    reference: Path,
    estimate: Path,
    output: Path,
    *,
    delta_s: float = 1.0,
    tolerance_s: float = 0.05,
    max_ref_gap_s: float | None = None,
) -> dict:
    """Score one estimate, keeping the original output directory layout."""
    return evaluate_many(
        reference,
        {".": estimate},
        output,
        delta_s=delta_s,
        tolerance_s=tolerance_s,
        max_ref_gap_s=max_ref_gap_s,
    )["."]


def evaluate_many(
    reference: Path,
    estimates: dict[str, Path],
    output: Path,
    *,
    delta_s: float = 1.0,
    tolerance_s: float = 0.05,
    max_ref_gap_s: float | None = None,
    comparison_plot: bool = False,
) -> dict[str, dict]:
    """Score named methods on common reference poses and pairs, writing output/name/."""
    if not estimates or any(
        name != "." and (not name or name == ".." or Path(name).name != name) for name in estimates
    ):
        raise ValueError("Expected method names to be single directory names")
    if not np.isfinite([delta_s, tolerance_s]).all() or delta_s <= 0 or tolerance_s < 0:
        raise ValueError("Expected finite delta_s > 0 and tolerance_s >= 0")
    if max_ref_gap_s is not None and (not np.isfinite(max_ref_gap_s) or max_ref_gap_s <= 0):
        raise ValueError("Expected finite max_ref_gap_s > 0")
    ref = _read(reference)
    times = ref.timestamps
    segments = np.r_[0, np.cumsum(np.diff(times) > (max_ref_gap_s or np.inf))]
    # Choose endpoints on the full reference clock. A missing estimate can only
    # remove a pair, never shift an endpoint or snap a target past the last pose.
    targets = times + delta_s
    starts, ends = matching_time_indices(targets[targets <= times[-1]], times, tolerance_s)
    methods = {name: _read(path) for name, path in estimates.items()}
    matches = {}
    common = np.ones(ref.num_poses, dtype=bool)
    for name, est in methods.items():
        ref_ids, est_ids = matching_time_indices(times, est.timestamps, tolerance_s)
        lookup = np.full(ref.num_poses, -1, dtype=int)
        lookup[ref_ids] = est_ids
        common &= lookup >= 0
        matches[name] = lookup
    if not common.any():
        raise ValueError("No matching reference and estimate timestamps within tolerance")

    valid = common[starts] & common[ends] & (segments[starts] == segments[ends])
    for lookup in matches.values():
        valid &= lookup[starts] < lookup[ends]
    # Convert the shared pair indices to indices in the reduced trajectories.
    compact = np.cumsum(common) - 1
    i, j = compact[starts][valid], compact[ends][valid]
    ref.reduce_to_ids(np.flatnonzero(common))
    reports = {}
    curves = []
    for name, est in methods.items():
        report = {
            "reference_poses": len(times),
            "estimate_poses": est.num_poses,
            "delta_s": delta_s,
            "tolerance_s": tolerance_s,
            "alignment": "none",
            "max_ref_gap_s": max_ref_gap_s,
        }
        est.reduce_to_ids(matches[name][common])
        ape, rpe = _score(ref, est, i, j, segments[common], report, output / name)
        if comparison_plot:
            curves.append((name, est, ape, rpe, report))
        reports[name] = report
    if comparison_plot:
        _plot(output / "comparison.png", ref, segments[common], curves)
    return reports


def _score(ref, est, i, j, segments, report, output):
    ape = APE(PoseRelation.translation_part)
    ape.process_data((ref, est))

    # evo 1.38.3 does not support seconds in RPE.process_data. Use its SE(3)
    # operation on the actual time pairs and the same translation_part reduction.
    rpe = RPE(PoseRelation.translation_part, delta=report["delta_s"], delta_unit=Unit.seconds)
    rpe.delta_ids = j.tolist()
    q, p = ref.poses_se3, est.poses_se3
    rpe.E = [rpe.rpe_base(q[a], q[b], p[a], p[b]) for a, b in zip(i, j)]
    rpe.error = np.array([np.linalg.norm(error[:3, 3]) for error in rpe.E])
    report.update(ape_m=_stats(ape), rpe_m=_stats(rpe))
    output.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        output / "rpe.csv",
        np.column_stack(
            (ref.timestamps[i], ref.timestamps[j], est.timestamps[i], est.timestamps[j], rpe.error)
        ),
        delimiter=",",
        fmt="%.9f",
        comments="",
        header="ref_start_s,ref_end_s,est_start_s,est_end_s,rpe_m",
    )
    _plot(output / "figure.png", ref, segments, [("Estimate", est, ape, rpe, report)])
    (output / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return ape, rpe
