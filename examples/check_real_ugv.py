"""Run independent Talbot train/test trials, applying B1 correction on both sides."""

import json
import os
import sys
from pathlib import Path

# These are small dense blocks inside a sparse solve.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.spatial import cKDTree
from indoor_nav.dataset import Dataset
from indoor_nav.magpie import Channels, Reference, header_messages
from indoor_nav.magnetic import build_map, MAG_TOPIC
from indoor_nav.motion import Calibration
from indoor_nav.factor_graph import FactorGraph
from indoor_nav.pipeline import run_baseline, run_factor_graph

full = "--full" in sys.argv
margin = float(os.environ.get("UGV_MARGIN", "0"))
bandwidth = float(os.environ.get("UGV_BANDWIDTH", "0.25"))
sigma = float(os.environ.get("UGV_SIGMA", "1"))
max_iterations = int(os.environ.get("UGV_MAX_ITERATIONS", "1000"))
root = Path("results/ugv_real") / ("full" if full else "") / (f"margin_{margin:g}" if margin else "")
if bandwidth != 0.25:
    root = root / f"h_{bandwidth:g}"
if sigma != 1.0:
    root = root / f"sigma_{sigma:g}"
if max_iterations != 1000:
    root = root / f"iterations_{max_iterations}"
root.mkdir(exist_ok=True, parents=True)
b1 = json.loads(Path("configs/ugv_magnetometer_b1.json").read_text())["boards"]["B1"]
M, b = np.array(b1["M"]), np.array(b1["bias"])
cal = Calibration.from_dict(
    **json.loads(Path("configs/talbot_b1_approx.json").read_text(encoding="utf-8-sig"))
)
ch = Channels()


class Corrected(Dataset):
    def messages(self, *args, **kwargs):
        for msg in super().messages(*args, **kwargs):
            if msg.topic == MAG_TOPIC:
                assert msg.data.header.frame_id == "mag_B1"
                v = msg.data.magnetic_field
                v.x, v.y, v.z = M @ (np.array([v.x, v.y, v.z]) - b)
            yield msg


def full_source(i):
    src = Path("data/full") / f"talbot_{i}.bag"
    if not src.is_file() or not src.with_suffix(".crc").is_file():
        raise ValueError(f"Missing full recording or CRC receipt for {src}")
    return src


def train(i, correct):
    src = Path("data") / {47: "talbot_47.bag", 48: "talbot_mag_48.bag"}[i]
    if full and (not src.exists() or (Path("data/full") / f"talbot_{i}.bag").exists()):
        src = full_source(i)
    with (Corrected if correct else Dataset)(src) as ds:
        f = build_map(ds, [None], ch)
    f.metadata["correction_B1"] = dict(M=b1["M"], bias=b1["bias"]) if correct else None
    f.save(root / f"map_{i}_{'corrected' if correct else 'raw'}.json")
    return f


def run(i, limit=None, k=None):
    if k is None:
        k = {57: 47, 58: 47, 45: 48, 54: 48}[i]
    src = Path("data/survey") / f"talbot_{i}.bag"
    if full:
        if limit is not None or i in (47, 48):
            raise ValueError("Full held-out runs only")
        src = full_source(i)
    out = root / (str(i) if not limit else f"{i}_{limit:g}s")
    out.mkdir(exist_ok=True)
    truth = Reference(ch)
    with Dataset(src) as ds:
        poses = [
            (m.time_ns, *p.p)
            for m in header_messages(ds.messages(None, ch.topics, duration_s=limit), ch)
            if (p := truth.observe(m)) is not None
        ]
    a = np.asarray(poses)
    t = (a[:, 0] - a[0, 0]) * 1e-9
    rest = a[t <= 0.3, 1:]
    initial = float(np.max(np.linalg.norm(rest - rest[0], axis=1)))
    field = train(k, True)
    distances = cKDTree(field.cells[:, :2]).query(a[:, 1:3], k=2)[0]
    ok = (distances[:, 0] <= 3 * bandwidth) & (distances[:, 1] <= 5 * bandwidth)
    info = dict(
        initial_margin_m=margin,
        bandwidth_m=bandwidth,
        mag_sigma_ut=sigma,
        max_iterations=max_iterations,
        train=k,
        test=i,
        source=str(src),
        gaps_over_100ms=int(np.sum(np.diff(t) > .1)),
        gap_seconds=float(np.diff(t)[np.diff(t) > .1].sum()),
        covered_count=int(ok.sum()),
        nearest_m=float(distances[:, 0].min()),
        duration_s=float(t[-1]),
        initial_displacement_m=initial,
        start_xy=a[0, 1:3].tolist(),
        end_xy=a[-1, 1:3].tolist(),
        max_displacement_m=float(np.linalg.norm(a[:, 1:3] - a[0, 1:3], axis=1).max()),
        reference_coverage=float(ok.mean()),
        reference_count=len(a),
        first_covered_s=float(t[ok][0]) if ok.any() else None,
    )
    print(info, flush=True)
    options = dict(
        duration_s=limit,
        evaluation_options=dict(delta_s=1.0, max_ref_gap_s=0.1, tolerance_s=0.01),
        calibration_mode="kalibr-gyro-rest",
        stationary_s=0.3,
    )
    (out / "summary.json").write_text(json.dumps(info, indent=2))
    if initial > 0.025 or len(rest) < 5 or t[len(rest) - 1] < 0.24:
        if full:
            info["rejection"] = "initial_motion" if initial > 0.025 else "insufficient_rest_data"
            (out / "summary.json").write_text(json.dumps(info, indent=2))
            print("Rejected", i, info["rejection"], flush=True)
            return
        raise ValueError("Check initial motion")
    for mode in ("imu", "corrected", "raw"):
        try:
            with (Corrected if mode == "corrected" else Dataset)(src) as ds:
                if mode == "imu":
                    rep = run_baseline(ds, None, out / mode, ch, cal, **options)
                else:
                    graph = FactorGraph(
                        field if mode == "corrected" else train(k, False),
                        initial_margin_m=margin,
                        bandwidth_m=bandwidth,
                        mag_sigma_ut=sigma,
                        max_iterations=max_iterations,
                    )
                    rep = run_factor_graph(ds, None, out / mode, ch, cal, graph=graph, **options)
            g = rep.get("graph", {})
            info[mode] = {
                **{
                    name: g.get(name)
                    for name in (
                        "magnetic_factors",
                        "selected",
                        "iterations",
                        "cost_initial",
                        "cost_final",
                    )
                },
                **{name: rep["evaluation"][name] for name in ("ape_m", "rpe_m")},
            }
        except ValueError as ex:
            info[mode] = dict(error=str(ex))
        print(mode, info[mode], flush=True)
        (out / "summary.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    import threading
    from concurrent.futures import ThreadPoolExecutor

    # GTSAM traverses long elimination trees recursively on Windows.
    if sys.platform == "win32":
        threading.stack_size(128 * 1024**2)
    for s in sys.argv[1:]:
        if s == "--full":
            continue
        if full:
            i, k = map(int, s.split("/"))
            with ThreadPoolExecutor(1) as pool:
                pool.submit(run, i, k=k).result()
        else:
            i, _, duration = s.partition(":")
            with ThreadPoolExecutor(1) as pool:
                pool.submit(run, int(i), float(duration) if duration else None).result()
