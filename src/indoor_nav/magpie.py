"""Convert MagPIE2 ROS messages. Do not equate Tango transforms with wheel odometry."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial.transform import Rotation

from .motion import Imu, Pose, vector
from .rosbag import Message


@dataclass(frozen=True)
class Channels:
    imu: str = "/imu_chatter_B1"
    map_to_start: str | None = "/tango/transform/area_description_T_start_of_service"
    start_to_device: str = "/tango/transform/start_of_service_T_device"
    gyro_unit: str = "auto"

    def __post_init__(self):
        if self.gyro_unit not in {"auto", "deg/s", "rad/s"}:
            raise ValueError("Invalid gyro unit")
        names = [self.imu, self.start_to_device]
        if self.map_to_start is not None:
            names.append(self.map_to_start)
        if any(not n.startswith("/") or n == "/" for n in names) or len(set(names)) != len(names):
            raise ValueError("Select distinct absolute ROS topic names, e.g. /imu_chatter_B1")

    @property
    def topics(self) -> set[str]:
        names = {self.imu, self.start_to_device}
        if self.map_to_start is not None:
            names.add(self.map_to_start)
        return names

    @property
    def gyro_degrees(self) -> bool:
        if self.gyro_unit == "auto":
            return self.imu == "/camera/imu"
        return self.gyro_unit == "deg/s"


def _xyz(v):
    return vector([v.x, v.y, v.z])


def imu_sample(message: Message, *, degrees: bool) -> Imu:
    data = message.data
    try:
        omega = _xyz(data.angular_velocity)
        force = _xyz(data.linear_acceleration)
    except AttributeError as exc:
        raise ValueError(f"{message.topic}: expected Imu fields, got {message.msgtype}") from exc
    return Imu(message.time_ns, force, np.deg2rad(omega) if degrees else omega)


def _pose(raw) -> Pose:
    if hasattr(raw, "transforms"):
        if len(raw.transforms) != 1:
            raise ValueError("Expected exactly one transform. Select a dedicated Tango topic")
        raw = raw.transforms[0]
    raw = getattr(raw, "transform", raw)
    raw = getattr(raw, "pose", raw)
    if hasattr(raw, "translation"):
        p, q = raw.translation, raw.rotation
    elif hasattr(raw, "position"):
        p, q = raw.position, raw.orientation
    else:
        raise ValueError(f"Expected a Transform or Pose, got {type(raw).__name__}")
    quat = np.array([q.x, q.y, q.z, q.w])
    if not np.isclose(np.linalg.norm(quat), 1.0, atol=1e-3):
        raise ValueError("Invalid reference quaternion")
    return Pose(_xyz(p), Rotation.from_quat(quat))


class Reference:
    """Compose the latest available map_T_start with each new start_T_device."""

    def __init__(self, channels: Channels):
        self.channels = channels
        self.map_T_start = None

    def observe(self, message: Message) -> Pose | None:
        if message.topic == self.channels.map_to_start:
            self.map_T_start = _pose(message.data)
        if message.topic == self.channels.start_to_device:
            if self.channels.map_to_start is None:
                return _pose(message.data)
            if self.map_T_start is not None:
                return self.map_T_start.compose(_pose(message.data))
        return None


def magnitude(msg) -> float:
    try:
        v = msg.data.magnetic_field
    except AttributeError as exc:
        raise ValueError(f"{msg.topic}: expected MagneticField") from exc
    norm = float(np.linalg.norm([v.x, v.y, v.z]))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError(f"Invalid magnetic measurement on {msg.topic}")
    return norm


def header_messages(messages, channels, *, mag_topic=None):
    """Offline ordering within the selected bag prefix. No fitting to later poses."""
    events = {}
    first_imu = None
    for msg in messages:
        header = getattr(msg.data, "header", None)
        if header is None:
            raise ValueError(f"No header on {msg.topic}")
        t = header.stamp.sec * 10**9 + header.stamp.nanosec
        # A recorder can timestamp a message slightly before its sensor time.
        # Apply the same absolute prefix cutoff before ordering or initialization.
        if msg.window_end_ns is not None and t > msg.window_end_ns:
            continue
        key = (t, msg.topic)
        if key in events:
            if (
                msg.topic in (channels.imu, mag_topic)
                or getattr(msg.data, "transform", None) is None
            ):
                raise ValueError(f"Duplicate timestamp on {msg.topic}")
            if msg.data.transform != events[key].data.transform:
                raise ValueError(f"Conflicting transforms on {msg.topic}")
            continue
        events[key] = replace(msg, time_ns=t)
        if msg.topic == channels.imu:
            first_imu = t if first_imu is None else min(t, first_imu)
    if first_imu is None:
        raise ValueError("No IMU messages")
    order = {channels.map_to_start: 0, channels.start_to_device: 1, channels.imu: 2}
    if mag_topic:
        order[mag_topic] = 3
    for t, topic in sorted(events, key=lambda k: (k[0], order[k[1]])):
        if topic == channels.start_to_device and t < first_imu:
            continue
        yield events[t, topic]
