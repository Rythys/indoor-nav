import json
from io import StringIO
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from indoor_nav.magpie import Channels
from indoor_nav.motion import Calibration, DeadReckoner, Imu, Pose
from indoor_nav.pipeline import propagate
from indoor_nav.rosbag import Message


def config():
    return json.loads((Path(__file__).parents[1] / "configs/talbot_b1_approx.json").read_text())


def measured(cal, t, f, w):
    # Independent forward equation with raw biases outside both scale matrices.
    k = cal.kalibr
    return Imu(
        t,
        k.M_a @ f + cal.accel_bias,
        k.M_g @ k.C_gyro_i @ w + k.A @ k.C_gyro_i @ f + cal.gyro_bias,
    )


def test_kalibr_roundtrip_and_published_b1_values():
    cal = Calibration.from_dict(**config())
    k = cal.kalibr
    assert k.rostopic == "/imu_chatter_B1"
    assert k.update_rate == 105 and k.noise["gyroscope_random_walk"] == 1.7804e-5
    np.testing.assert_array_equal(cal.accel_bias, [0.10364866, -0.13398792, -0.01435157])
    np.testing.assert_array_equal(cal.gyro_bias, [-0.0087933359, -0.0037414868, -0.0067866562])
    f, w = np.array([3.0, 1.0, -9.0]), np.array([-0.8, 0.1, 0.9])
    m = k.correct(measured(cal, 42, f, w), cal.accel_bias, cal.gyro_bias)
    assert m.time_ns == 42
    np.testing.assert_allclose(m.force, f, atol=1e-14, rtol=0)
    np.testing.assert_allclose(m.omega, w, atol=1e-14, rtol=0)


def test_rest_levels_imu_preserves_heading_and_does_not_zero_residual_biases():
    cal = Calibration.from_dict(**config())
    ba, bg = cal.accel_bias.copy(), cal.gyro_bias.copy()
    prior = Rotation.from_euler("ZYX", [1.4, 0.02, -0.03])
    start = Pose(np.array([1.0, 2.0, 3.0]), prior * cal.device_T_imu.r.inv())
    dr = DeadReckoner(0, start, cal, stationary_s=0.3)
    target = Rotation.from_euler("ZYX", [1.4, -0.04, 0.06])
    f = target.inv().apply([0, 0, cal.g + 0.006])
    w = np.array([0.003, -0.001, 0.0])
    for i in range(31):
        dr.step(measured(cal, i * 10**7, f, w))
    np.testing.assert_allclose(dr.imu.r.as_matrix(), target.as_matrix(), atol=1e-12)
    np.testing.assert_allclose(dr.pose.p, start.p)
    np.testing.assert_array_equal(dr.v, np.zeros(3))
    assert dr.rest_check["gravity_norm_error_m_s2"] == pytest.approx(0.006)
    np.testing.assert_allclose(dr.rest_check["mean_corrected_omega_rad_s"], w, atol=1e-12)
    dr.step(measured(cal, 310_000_000, f, w))
    np.testing.assert_allclose((target.inv() * dr.imu.r).as_rotvec(), 0.01 * w, atol=1e-12)
    for actual, expected in [(dr.ba, ba), (dr.bg, bg), (cal.accel_bias, ba), (cal.gyro_bias, bg)]:
        np.testing.assert_array_equal(actual, expected)


def test_kalibr_rejects_motion_wrong_sensor_and_bad_config():
    cfg = config()
    cal = Calibration.from_dict(**cfg)
    dr = DeadReckoner(0, cal.device_T_imu.inverse(), cal, stationary_s=0.1)
    with pytest.raises(ValueError, match="inconsistent"):
        for i in range(11):
            dr.step(measured(cal, i * 10**7, [0, 0, cal.g], [0, 0, -0.6]))
    for ch in [Channels(imu="/imu_chatter_B2"), Channels(gyro_unit="deg/s")]:
        with pytest.raises(ValueError, match="Kalibr requires"):
            propagate([], ch, cal, StringIO(), StringIO(), stationary_s=0.3)
    cfg["kalibr"]["M_g"][2][2] = 0
    with pytest.raises(ValueError, match="Ill-conditioned"):
        Calibration.from_dict(**cfg)
    del cfg["gyro_bias"]
    with pytest.raises(ValueError, match="biases"):
        Calibration.from_dict(**cfg)


@pytest.mark.parametrize("stop", [0.1, 0.105])
def test_gyro_rest_recovers_raw_bias_and_corrects_both_endpoints(stop):
    cal = Calibration.from_dict(**config())
    old = cal.gyro_bias.copy()
    delta = np.array([0.003, -0.002, 0.004])
    dr = DeadReckoner(
        0, cal.device_T_imu.inverse(), cal, stationary_s=stop, estimate_gyro_bias=True
    )
    for i in range(12):
        m = measured(cal, i * 10**7, [0, 0, cal.g], [0, 0, 0])
        dr.step(Imu(m.time_ns, m.force, m.omega + delta))
    np.testing.assert_allclose(dr.bg, old + delta, atol=1e-14)
    np.testing.assert_array_equal(cal.gyro_bias, old)
    np.testing.assert_array_equal(dr.ba, cal.accel_bias)
    np.testing.assert_allclose(dr.imu.r.as_rotvec(), 0, atol=1e-14)
    np.testing.assert_allclose(dr.v, 0, atol=1e-14)


def test_modes_require_applicable_inputs():
    cal = Calibration.from_dict(**config())
    for mode in ("kalibr-gyro-rest", "legacy"):
        with pytest.raises(ValueError, match="stationary"):
            propagate(
                [],
                Channels(),
                cal,
                StringIO(),
                StringIO(),
                velocity=np.zeros(3),
                calibration_mode=mode,
            )
    with pytest.raises(ValueError, match="Kalibr matrices"):
        propagate(
            [],
            Channels(),
            Calibration(cal.device_T_imu),
            StringIO(),
            StringIO(),
            stationary_s=0.3,
            calibration_mode="kalibr-gyro-rest",
        )


@pytest.mark.parametrize(
    "mode,source",
    [
        ("config", "fixed_config"),
        ("kalibr", "fixed_config"),
        ("kalibr-gyro-rest", "fixed_accel_rest_gyro"),
        ("legacy", "initial_rest"),
    ],
)
def test_kalibr_ignores_later_tango_even_during_alignment(mode, source):
    ch = Channels()
    cal = Calibration.from_dict(**config())

    def xyz(v):
        return NS(x=v[0], y=v[1], z=v[2])

    def tf(x, r):
        q = r.as_quat()
        return NS(translation=xyz([x, 0, 0]), rotation=NS(x=q[0], y=q[1], z=q[2], w=q[3]))

    def run(change):
        rows = [
            Message(ch.map_to_start, "", 0, tf(1, Rotation.identity())),
            Message(ch.start_to_device, "", 0, tf(2, cal.device_T_imu.r.inv())),
        ]
        for i in range(51):
            t = i * 10**7
            if i in (4, 40):
                for topic in [ch.map_to_start, ch.start_to_device]:
                    rows.append(Message(topic, "", t, tf(change, Rotation.from_euler("z", change))))
            m = measured(cal, t, [0.1, 0, cal.g], [0, 0, 0.001])
            data = NS(linear_acceleration=xyz(m.force), angular_velocity=xyz(m.omega))
            rows.append(Message(ch.imu, "", t, data))
        est, ref = StringIO(), StringIO()
        stats = propagate(rows, ch, cal, est, ref, stationary_s=0.3, calibration_mode=mode)
        assert stats["bias_source"] == source
        assert stats["calibration_mode"] == ("kalibr" if mode == "config" else mode)
        assert stats["initial_velocity_m_s"] == [0, 0, 0]
        return est.getvalue(), ref.getvalue()

    original, ref = run(0)
    changed, ref2 = run(1234)
    assert original == changed and ref != ref2
