import json
from unittest.mock import patch

import numpy as np
import pytest

from indoor_nav.evaluation import _plot_modules, evaluate, evaluate_many


def _tum(path, times, shift=0.0, quaternion=(0, 0, 0, 1)):
    with path.open("w", encoding="utf-8") as file:
        for t in times:
            print(t, t + shift, 0, 0, *quaternion, file=file)
    return path


def test_constant_offset_is_not_aligned_away(tmp_path):
    reference = _tum(tmp_path / "ref.tum", [0, 0.4, 1, 1.4, 2])
    estimate = _tum(tmp_path / "est.tum", [0, 0.4, 1, 1.4, 2], shift=2)
    out = tmp_path / "scores"
    report = evaluate(reference, estimate, out)
    assert report["ape_m"] == pytest.approx(dict(count=5, rmse=2, mean=2, p95=2))
    assert report["rpe_m"] == pytest.approx(dict(count=3, rmse=0, mean=0, p95=0))
    assert report == json.loads((out / "metrics.json").read_text())
    assert (out / "figure.png").read_bytes().startswith(b"\x89PNG")


def test_missing_estimate_does_not_change_reference_pairs(tmp_path):
    # 1.04 is within 50 ms of 1, but replacing the missing pose would change
    # the reference interval in one method only.
    reference = _tum(tmp_path / "ref.tum", [0, 0.5, 1, 1.04, 1.5])
    estimate = _tum(tmp_path / "est.tum", [0, 0.5, 1.07, 1.5])
    report = evaluate(reference, estimate, tmp_path)
    assert report["reference_poses"] == 5
    assert report["ape_m"]["count"] == 4
    assert report["rpe_m"]["count"] == 1
    pairs = np.loadtxt(tmp_path / "rpe.csv", delimiter=",", skiprows=1)
    assert pairs == pytest.approx([0.5, 1.5, 0.5, 1.5, 0])


def test_relative_translation_accounts_for_orientation(tmp_path):
    reference = _tum(tmp_path / "ref.tum", [0, 1])
    estimate = _tum(tmp_path / "est.tum", [0, 1], quaternion=(0, 0, 1, 0))
    report = evaluate(reference, estimate, tmp_path)
    assert report["ape_m"]["rmse"] == 0
    assert report["rpe_m"]["rmse"] == pytest.approx(2)


def test_time_tolerance_does_not_duplicate_final_endpoint(tmp_path):
    path = _tum(tmp_path / "dense.tum", np.arange(101) / 100)
    report = evaluate(path, path, tmp_path)
    assert report["rpe_m"]["count"] == 1


def test_no_pairs_is_distinct_from_zero_error(tmp_path):
    path = _tum(tmp_path / "short.tum", [0, 0.2])
    report = evaluate(path, path, tmp_path)
    assert report["rpe_m"]["count"] == 0
    assert report["rpe_m"]["rmse"] is None
    assert report["ape_m"]["rmse"] == 0


def test_rpe_excludes_reference_outage(tmp_path):
    path = _tum(tmp_path / "gap.tum", [0, 0.5, 1, 2, 2.5, 3])
    report = evaluate(path, path, tmp_path, max_ref_gap_s=0.6)
    assert report["ape_m"]["count"] == 6
    assert report["rpe_m"]["count"] == 2


def test_common_pairs_are_chosen_before_filtering_missing_poses(tmp_path):
    times = [0, 0.5, 1, 1.04, 1.5, 2, 2.5]
    ref = _tum(tmp_path / "ref.tum", times)
    sparse = _tum(tmp_path / "sparse.tum", [0, 0.5, 1.07, 1.5, 2, 2.5], shift=2)
    scores = evaluate_many(ref, {"full": ref, "sparse": sparse}, tmp_path)
    for method, report in scores.items():
        assert report["ape_m"]["count"] == 6
        assert report["rpe_m"]["count"] == 3
        pairs = np.loadtxt(tmp_path / method / "rpe.csv", delimiter=",", skiprows=1)
        # Neither method may substitute 0 -> 1.04 for 0 -> 1.
        np.testing.assert_allclose(pairs[:, :2], [[0.5, 1.5], [1.04, 2], [1.5, 2.5]])
    assert scores["sparse"]["ape_m"]["rmse"] > 2
    assert scores["full"]["rpe_m"]["rmse"] == 0


def test_irregular_clock_and_vertical_drift(tmp_path):
    times = [0, 0.15, 0.44, 1.01, 1.15, 1.41, 1.7, 2.02]
    ref = _tum(tmp_path / "ref.tum", times)
    est = tmp_path / "est.tum"
    poses = np.loadtxt(ref)
    poses[:, 3] = [0, 0, 0, 1, 2, 4, 6, 8]
    np.savetxt(est, poses)
    report = evaluate(ref, est, tmp_path, tolerance_s=0.02)
    # 0.44 -> 1.41 misses the tolerance. The valid pairs span 3, 3 and 4 indices.
    pairs = np.loadtxt(tmp_path / "rpe.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(
        pairs[:, [0, 1, 4]], [[0, 1.01, 1], [0.15, 1.15, 2], [1.01, 2.02, 7]]
    )
    assert report["ape_m"]["rmse"] == pytest.approx(np.sqrt(121 / 8))
    assert report["rpe_m"] == pytest.approx(dict(count=3, rmse=np.sqrt(18), mean=10 / 3, p95=6.5))


def test_evo_plots_do_not_connect_segments(tmp_path):
    path = _tum(tmp_path / "gap.tum", [10, 10.5, 11, 12, 12.5, 13])
    plot, plt = _plot_modules()
    figures = plt.get_fignums()
    with (
        patch.object(plot, "traj", wraps=plot.traj) as trajectories,
        patch.object(plot, "error_array", wraps=plot.error_array) as errors,
    ):
        evaluate(path, path, tmp_path, max_ref_gap_s=0.6)
    assert plt.get_fignums() == figures
    assert [call.args[2].num_poses for call in trajectories.call_args_list] == [3, 3, 3, 3]
    ape, rpe = errors.call_args_list
    np.testing.assert_allclose(ape.kwargs["x_array"], [0, 0.5, 1, np.nan, 2, 2.5, 3])
    np.testing.assert_allclose(rpe.kwargs["x_array"], [1, np.nan, 3])
    np.testing.assert_allclose(rpe.args[1], [0, np.nan, 0])


def test_invalid_or_disjoint_clocks(tmp_path):
    reference = _tum(tmp_path / "ref.tum", [0, 1])
    other = tmp_path / "est.tum"
    with pytest.raises(ValueError, match="strictly increasing"):
        evaluate(reference, _tum(other, [1, 1]), tmp_path)
    with pytest.raises(ValueError, match="No matching"):
        evaluate(reference, _tum(other, [2, 3]), tmp_path)
    with pytest.raises(ValueError, match="delta_s"):
        evaluate(reference, reference, tmp_path, delta_s=0)
