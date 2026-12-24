from io import StringIO
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from indoor_nav.magpie import Channels, imu_sample
from indoor_nav.motion import Calibration, DeadReckoner, Imu, Pose, vector
from indoor_nav.pipeline import propagate
from indoor_nav.rosbag import Message


IDENTITY = Pose(np.zeros(3), Rotation.identity())
CAL = Calibration(IDENTITY)
Z = np.array([0, 0, CAL.g])


def test_motion_with_nonuniform_dt_and_known_initial_velocity():
    start = Pose(vector([3, -2, 1]), Rotation.from_euler("z", 90, degrees=True))
    dr = DeadReckoner(0, start, CAL, velocity=[1, 0, 0])
    for ms in [0, 3, 10, 63, 130, 200]:
        pose = dr.step(Imu(ms * 10**6, Z + [2, 0, 0], np.zeros(3)))
    np.testing.assert_allclose(pose.p, [3.2, -1.96, 1], atol=1e-12)
    np.testing.assert_allclose(dr.v, [1, 0.4, 0], atol=1e-12)


def test_rotated_imu_and_lever_arm_while_rotating_about_imu():
    mount = Pose(vector([1, 0, 0]), Rotation.from_euler("x", 90, degrees=True))
    dr = DeadReckoner(0, IDENTITY, Calibration(mount), velocity=[0, 0, 0])
    f, w = mount.r.inv().apply([Z, [0, 0, np.pi / 2]])
    for i in range(101):
        pose = dr.step(Imu(i * 10**7, f, w))
    np.testing.assert_allclose(pose.p, [1, -1, 0], atol=1e-12)
    np.testing.assert_allclose(pose.r.as_rotvec(), [0, 0, np.pi / 2], atol=1e-12)


def test_known_stop_estimates_bias_only_from_confirmed_prefix():
    dr = DeadReckoner(0, IDENTITY, CAL, stationary_s=0.105)
    ba = vector([0.01, 0.04, -0.02])
    bg = vector([-0.01, 0.01, 0.005])
    for i in range(101):
        pose = dr.step(Imu(i * 10**7, Z + ba, bg))
    assert dr.rest_count == 11
    np.testing.assert_allclose(dr.ba, ba)
    np.testing.assert_allclose(dr.bg, bg)
    np.testing.assert_allclose(pose.p, [0, 0, 0], atol=1e-12)


def test_no_implicit_rest_and_reject_bad_time_or_motion():
    with pytest.raises(ValueError, match="velocity"):
        DeadReckoner(0, IDENTITY, CAL)
    dr = DeadReckoner(0, IDENTITY, CAL, velocity=[0, 0, 0])
    dr.step(Imu(0, Z, np.zeros(3)))
    with pytest.raises(ValueError, match="increase"):
        dr.step(Imu(0, Z, np.zeros(3)))
    with pytest.raises(ValueError, match="gap"):
        dr.step(Imu(200_000_000, Z, np.zeros(3)))
    dr = DeadReckoner(0, IDENTITY, CAL, stationary_s=0.1)
    with pytest.raises(ValueError, match="inconsistent"):
        for i in range(11):
            dr.step(Imu(i * 10**7, Z, vector([0, 0, 0.2])))


def _xyz(x, y, z):
    return NS(x=x, y=y, z=z)


def _transform(dx):
    return NS(translation=_xyz(dx, 0, 0), rotation=NS(x=0, y=0, z=0, w=1))


def test_tango_changes_after_initialization_cannot_steer_model():
    topics = Channels()
    data = NS(linear_acceleration=_xyz(0, 0, CAL.g), angular_velocity=_xyz(0, 0, 0))

    def run(dx):
        rows = [
            Message(topics.map_to_start, "", 0, _transform(1)),
            Message(topics.start_to_device, "", 0, _transform(2)),
            Message(topics.imu, "", 0, data),
            Message(topics.map_to_start, "", 10**7, _transform(dx)),
            Message(topics.start_to_device, "", 10**7, _transform(2 * dx)),
            Message(topics.imu, "", 10**7, data),
        ]
        estimate, reference = StringIO(), StringIO()
        propagate(rows, topics, CAL, estimate, reference, velocity=[1, 0, 0])
        return estimate.getvalue(), reference.getvalue()

    first, ref = run(1)
    other, modified = run(1000)
    assert first == other and ref != modified
    assert float(first.splitlines()[1].split()[1]) == pytest.approx(3.01)


def test_camera_gyro_is_convertible_without_using_fused_orientation():
    channels = Channels(imu="/camera/imu")
    data = NS(linear_acceleration=_xyz(*Z), angular_velocity=_xyz(0, 0, 180))
    sample = imu_sample(Message(channels.imu, "", 0, data), degrees=channels.gyro_degrees)
    np.testing.assert_allclose(sample.omega, [0, 0, np.pi])
    assert not Channels().gyro_degrees
