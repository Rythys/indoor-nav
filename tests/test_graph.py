from io import StringIO

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from examples.make_demo import make_demo
from indoor_nav.dataset import Dataset
from indoor_nav.magnetic import MAG_TOPIC, FieldModel, MagneticMap, build_map, interpolate
from indoor_nav.magpie import Channels, header_messages
from indoor_nav.motion import Calibration, Pose
from indoor_nav.pipeline import propagate, run_baseline, run_factor_graph
from indoor_nav.rosbag import extract

CHANNELS = Channels()
CAL = Calibration(Pose(np.zeros(3), Rotation.identity()))


@pytest.fixture
def graph_class():
    pytest.importorskip("gtsam")
    from indoor_nav.factor_graph import FactorGraph

    return FactorGraph


@pytest.fixture
def trial(tmp_path):
    make_demo(tmp_path / "train.bag", seed=1, turn_deg=0)
    make_demo(tmp_path / "test.bag", seed=2, turn_deg=0)
    with Dataset(tmp_path) as ds:
        field = build_map(ds, ["train.bag"], CHANNELS)
        path = tmp_path / "map.json"
        field.save(path)
        yield ds, MagneticMap.load(path)


def test_interpolate_no_extrapolation_or_crossing_gaps():
    epoch = 1_700_000_000_000_000_000
    t = epoch + np.array([0, 10, 1000, 1010])
    q = epoch + np.array([-1, 0, 5, 10, 500, 1000, 1009, 1011])
    ids, values = interpolate(t, [0, 1, 2, 3], q, 1e-8)
    np.testing.assert_array_equal(ids, [1, 2, 3, 5, 6])
    np.testing.assert_allclose(values, [0, 0.5, 1, 2, 2.9])


def test_training_only_map_and_repeated_runs(trial):
    ds, field = trial
    assert field.metadata["train"][0]["matched"] == 1001
    assert field.topic == MAG_TOPIC
    np.testing.assert_array_equal(field.cells, build_map(ds, ["train.bag"], CHANNELS).cells)
    with pytest.raises(ValueError, match="training trial"):
        field.check_trial("train.bag", CHANNELS)
    with pytest.raises(ValueError, match="Duplicate training"):
        build_map(ds, ["train.bag", "train.bag"], CHANNELS)
    with pytest.raises(ValueError, match="channels"):
        field.check_trial("test.bag", Channels(imu="/other"))


def test_initial_margin_preserves_final_coverage(trial, graph_class):
    _, field = trial
    model = FieldModel(field, 0.25)
    point = field.cells[field.cells[:, 0].argmax(), :2] + [0.5, 0]
    assert model.supported(point)
    assert not model.supported(point, margin_m=0.375)
    assert model.supported(point)
    with pytest.raises(ValueError, match="margin"):
        graph_class(field, initial_margin_m=0.75)


def test_field_factor_jacobian_with_lever_arm(trial, graph_class):
    import gtsam as g
    from indoor_nav.factor_graph import field_residual

    _, field = trial
    model = FieldModel(field, 0.3)
    pose = g.Pose3(g.Rot3.Ypr(0.7, -0.3, 0.2), np.array([5.0, -1.5, 0.1]))
    lever = np.array([0.1, -0.2, 0.14])
    H = [None]
    field_residual(pose, lever, model, 48, H)
    eps = 1e-6

    def residual(d):
        return field_residual(pose.retract(d), lever, model, 48)[0]

    numeric = [(residual(d) - residual(-d)) / (2 * eps) for d in eps * np.eye(6)]
    assert np.linalg.norm(H[0][0, :3]) > 1e-3
    np.testing.assert_allclose(H[0][0], numeric, atol=1e-7)


@pytest.mark.parametrize("init", [{"stationary_s": 1.003}, {"velocity": [0.1, 0.2, -0.1]}])
def test_control_reproduces_baseline_during_turn(tmp_path, graph_class, init):
    path = tmp_path / "turn.bag"
    make_demo(path, turn_deg=200)
    cal = Calibration(Pose(np.array([0.4, -0.1, 0]), Rotation.from_euler("z", 0.25)))
    a, b = tmp_path / "dr", tmp_path / "fg"
    with Dataset(path) as ds:
        run_baseline(ds, None, a, CHANNELS, cal, **init)
        stats = run_factor_graph(ds, None, b, CHANNELS, cal, graph=graph_class(None), **init)
    assert stats["graph"]["mode"] == "imu_only"
    assert stats["graph"]["cost_initial"] < 1e-10
    assert (a / "reference.tum").read_bytes() == (b / "reference.tum").read_bytes()
    np.testing.assert_allclose(
        np.loadtxt(a / "estimate.tum"), np.loadtxt(b / "estimate.tum"), rtol=0, atol=1e-10
    )


def test_map_graph_evo_and_later_tango_isolation(trial, tmp_path, graph_class):
    from indoor_nav.evaluation import evaluate_many

    ds, field = trial
    graph = graph_class(field, mag_sigma_ut=0.02, max_iterations=5)
    opts = dict(velocity=[0, 0, 0], duration_s=4)
    a, b = tmp_path / "baseline", tmp_path / "graph"
    run_baseline(ds, "test.bag", a, CHANNELS, CAL, **opts)
    stats = run_factor_graph(ds, "test.bag", b, CHANNELS, CAL, graph=graph, **opts)
    report = stats["graph"]
    assert report["magnetic_factors"] == 40
    assert report["cost_final"] < report["cost_initial"]
    assert report["iteration_limit_reached"] == (report["iterations"] == 5)
    assert (a / "reference.tum").read_bytes() == (b / "reference.tum").read_bytes()
    est = {name: path / "estimate.tum" for name, path in (("baseline", a), ("graph", b))}
    dr, fg = (np.loadtxt(f) for f in est.values())
    np.testing.assert_array_equal(dr[:, 0], fg[:, 0])
    assert np.linalg.norm(dr[-1, 1:4] - fg[-1, 1:4]) > 0.01
    scores = evaluate_many(a / "reference.tum", est, tmp_path, comparison_plot=True)
    assert scores["graph"]["ape_m"]["count"] == 81
    assert scores["graph"]["rpe_m"]["count"] == 61
    assert (tmp_path / "comparison.png").read_bytes().startswith(b"\x89PNG")
    pairs = [np.loadtxt(d / "rpe.csv", skiprows=1, delimiter=",") for d in (a, b)]
    np.testing.assert_array_equal(pairs[0][:, :4], pairs[1][:, :4])

    rows = ds.messages("test.bag", CHANNELS.topics | {field.topic}, duration_s=4)
    ordered = header_messages(rows, CHANNELS, mag_topic=field.topic)
    without_gt = [
        m
        for m in ordered
        if m.topic not in (CHANNELS.map_to_start, CHANNELS.start_to_device)
        or m.time_ns == stats["start_ns"]
    ]
    result = StringIO()
    propagate(without_gt, CHANNELS, CAL, result, StringIO(), graph=graph, velocity=[0, 0, 0])
    assert result.getvalue() == est["graph"].read_text()


def test_raw_prefix_invariant_to_future_imu_and_field(tmp_path, trial, graph_class):
    _, field = trial
    # The two bags use the same noise seed and differ only after t=3.5 s.
    make_demo(tmp_path / "other.bag", seed=2, turn_deg=90)
    graph = graph_class(field, mag_sigma_ut=0.02, max_iterations=3)
    with Dataset(tmp_path) as ds:
        for name in ("test", "other"):
            report = run_factor_graph(
                ds,
                name + ".bag",
                tmp_path / name,
                CHANNELS,
                CAL,
                graph=graph,
                duration_s=3.5,
                velocity=[0, 0, 0],
            )
            assert report["graph"]["samples"] == 351
            assert report["duration_s"] == pytest.approx(3.5)
    assert (tmp_path / "test/estimate.tum").read_bytes() == (
        tmp_path / "other/estimate.tum"
    ).read_bytes()


def test_missing_field_renamed_train_and_no_coverage(tmp_path, trial, graph_class):
    ds, field = trial
    output = tmp_path / "out"
    graph = graph_class(field)
    with ds.open("test.bag") as stream:
        extract(stream, tmp_path / "no_mag.bag", CHANNELS.topics)
    (tmp_path / "alias.bag").write_bytes((tmp_path / "train.bag").read_bytes())
    make_demo(tmp_path / "far.bag", start_xy=(35, 40), seed=3)
    with Dataset(tmp_path) as data:

        def run(name, **options):
            return run_factor_graph(
                data,
                name + ".bag",
                output,
                CHANNELS,
                CAL,
                graph=graph,
                duration_s=1,
                velocity=[0, 0, 0],
                **options,
            )

        with pytest.raises(ValueError, match="No /mag"):
            run("no_mag")
        with pytest.raises(ValueError, match="training trial"):
            run("alias")
        with pytest.raises(ValueError, match="clock header"):
            run("far", clock="bag")
        assert not (output / "estimate.tum").exists()
        report = run("far")["graph"]
        assert report["mode"] == "outside_map"
        assert report["selected"] == report["outside_map"] == 10
        assert report["magnetic_factors"] == 0
