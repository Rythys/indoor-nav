"""Generate a small synthetic ROS1 run for an offline end-to-end check."""

import argparse
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_typestore


def _ramp(t, duration):
    """Half-cosine transition from 0 to 1 and its time derivative."""
    phase = np.pi * np.clip(t / duration, 0, 1)
    return (1 - np.cos(phase)) / 2, np.pi * np.sin(phase) / (2 * duration)


def make_demo(
    path: Path,
    *,
    turn_deg: float = 90,
    seed: int = 42,
    start_xy=(0.0, 0.0),
    speed_scale=1.0,
    mag_noise_ut=0.0,
) -> None:
    """Write 10 s of planar motion. Device and B1 frames coincide, z points up."""
    rng = np.random.default_rng(seed)
    t = np.arange(1001) / 100
    up, accel = _ramp(t - 1.5, 2)
    down, brake = _ramp(t - 6.5, 2)
    speed = speed_scale * (up - down)
    turn, rate = _ramp(t - 3.5, 3)
    yaw, omega = turn * np.deg2rad(turn_deg), rate * np.deg2rad(turn_deg)
    c, s = np.cos(yaw), np.sin(yaw)

    # Reference integrates prescribed velocity independently of the IMU samples.
    velocity = np.column_stack((speed * c, speed * s))
    xy = np.zeros_like(velocity)
    xy[1:] = np.cumsum((velocity[:-1] + velocity[1:]) / 200, axis=0)
    xy += start_xy
    specific_force = np.column_stack(
        (speed_scale * (accel - brake), speed * omega, np.full_like(t, 9.80665))
    )
    specific_force += [0.012, -0.008, 0.015] + rng.normal(0, 0.001, (len(t), 3))
    gyro = [0.0004, -0.0003, 0.001] + rng.normal(0, 0.00005, (len(t), 3))
    gyro[:, 2] += omega

    store = get_typestore(Stores.ROS1_NOETIC)
    Time = store.types["builtin_interfaces/msg/Time"]
    Header = store.types["std_msgs/msg/Header"]
    Vector = store.types["geometry_msgs/msg/Vector3"]
    Quaternion = store.types["geometry_msgs/msg/Quaternion"]
    Transform = store.types["geometry_msgs/msg/Transform"]
    Stamped = store.types["geometry_msgs/msg/TransformStamped"]
    Imu = store.types["sensor_msgs/msg/Imu"]
    MagneticField = store.types["sensor_msgs/msg/MagneticField"]

    def rotation(angle):
        return Quaternion(0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2))

    path.parent.mkdir(parents=True, exist_ok=True)
    with Writer(path) as bag:
        bag.chunk_threshold = 32 * 1024
        root = "/tango/transform/"
        static = bag.add_connection(
            root + "area_description_T_start_of_service",
            Stamped.__msgtype__,
            typestore=store,
            latching=1,
        )
        device = bag.add_connection(
            root + "start_of_service_T_device", Stamped.__msgtype__, typestore=store
        )
        imu = bag.add_connection("/imu_chatter_B1", Imu.__msgtype__, typestore=store)
        mag = bag.add_connection("/mag_chatter_B1", MagneticField.__msgtype__, typestore=store)

        def write(connection, msg):
            stamp = msg.header.stamp
            timestamp = stamp.sec * 10**9 + stamp.nanosec
            bag.write(connection, timestamp, store.serialize_ros1(msg, connection.msgtype))

        transform = Transform(Vector(4.0, -2.0, 0.0), rotation(np.pi / 6))
        origin = Header(0, Time(1_700_000_000, 0), "area_description")
        write(static, Stamped(origin, "start_of_service", transform))
        unknown_orientation = np.zeros(9)
        unknown_orientation[0] = -1
        for i, (x, y) in enumerate(xy):
            stamp = Time(1_700_000_000 + i // 100, i % 100 * 10_000_000)
            if i % 5 == 0:
                header = Header(i // 5, stamp, "start_of_service")
                pose = Transform(Vector(x, y, 0.0), rotation(yaw[i]))
                write(device, Stamped(header, "device", pose))
            header = Header(i, stamp, "B1")
            write(
                imu,
                Imu(
                    header,
                    rotation(0.0),
                    unknown_orientation,
                    Vector(*gyro[i]),
                    np.eye(3).ravel() * 0.00005**2,
                    Vector(*specific_force[i]),
                    np.eye(3).ravel() * 0.001**2,
                ),
            )
            # Synthetic spatial field, in microtesla as in MagPIE2 B1.
            bx, by = 19 + 1.5 * x, -6 + y
            measured = (c[i] * bx + s[i] * by, -s[i] * bx + c[i] * by, -45 + 0.3 * x)
            if mag_noise_ut:
                measured = measured + rng.normal(0, mag_noise_ut, 3)
            field = Vector(*measured)
            write(mag, MagneticField(header, field, np.zeros(9)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--turn", type=float, default=90, help="Turn angle in degrees")
    args = parser.parse_args()
    make_demo(args.path, turn_deg=args.turn)
