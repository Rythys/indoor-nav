"""Inertial propagation. All rotations map local column vectors into the parent frame."""

from dataclasses import dataclass, field
from math import isfinite

import numpy as np
from scipy.spatial.transform import Rotation


def vector(values) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError(f"Expected a finite 3-vector, got {values}")
    return v


@dataclass(frozen=True)
class Pose:
    p: np.ndarray
    r: Rotation

    def compose(self, child: "Pose") -> "Pose":
        return Pose(self.p + self.r.apply(child.p), self.r * child.r)

    def inverse(self) -> "Pose":
        r = self.r.inv()
        return Pose(-r.apply(self.p), r)


@dataclass(frozen=True)
class Imu:
    time_ns: int
    force: np.ndarray  # specific force in m/s², including support against gravity
    omega: np.ndarray  # rad/s


@dataclass(frozen=True)
class MotionStep:
    """One moving interval, with the nominal state at its left endpoint."""

    start: Pose
    velocity: np.ndarray
    end_ns: int
    dt: float
    force_left: np.ndarray  # midpoint specific force expressed in the starting axes
    omega: np.ndarray


@dataclass(frozen=True)
class Kalibr:
    """Forward scale-misalignment model. C_gyro_i maps IMU into gyro axes."""

    rostopic: str
    update_rate: float
    M_a: np.ndarray
    M_g: np.ndarray
    C_gyro_i: np.ndarray
    A: np.ndarray
    noise: dict[str, float]

    def __post_init__(self):
        for key in ("M_a", "M_g", "C_gyro_i", "A"):
            matrix = np.array(getattr(self, key), dtype=float)
            if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
                raise ValueError(f"{key} must be a finite 3x3 matrix")
            matrix.setflags(write=False)
            object.__setattr__(self, key, matrix)
        c = self.C_gyro_i
        if not np.allclose(c.T @ c, np.eye(3), atol=1e-8) or np.linalg.det(c) < 0:
            raise ValueError("C_gyro_i must be a proper rotation")
        for matrix in (self.M_a, self.M_g):
            if np.linalg.cond(matrix) > 1e8:
                raise ValueError("Ill-conditioned Kalibr scale matrix")
        if any(not isfinite(x) or x <= 0 for x in (self.update_rate, *self.noise.values())):
            raise ValueError("Invalid Kalibr noise or update rate")

    def correct(self, m: Imu, ba: np.ndarray, bg: np.ndarray) -> Imu:
        # Kalibr IccSensors.py: y_g = M_g C omega + A C f + b_g.
        f = np.linalg.solve(self.M_a, m.force - ba)
        c = self.C_gyro_i
        omega = c.T @ np.linalg.solve(self.M_g, m.omega - bg - self.A @ (c @ f))
        return Imu(m.time_ns, f, omega)


def level_with_heading(prior: Rotation, up: np.ndarray) -> Rotation:
    """Set roll/pitch from measured up. Keep the map azimuth of the IMU X axis."""
    x, y, z = up
    east, north, _ = prior.apply([1, 0, 0])
    if np.hypot(east, north) < 1e-8 or np.hypot(y, z) < 1e-8:
        raise ValueError("IMU X axis is vertical. Heading is undefined")
    yaw = np.arctan2(north, east)
    pitch = np.arctan2(-x, np.hypot(y, z))
    roll = np.arctan2(y, z)
    return Rotation.from_euler("ZYX", [yaw, pitch, roll])


@dataclass(frozen=True)
class Calibration:
    device_T_imu: Pose
    accel_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    gyro_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    g: float = 9.80665
    kalibr: Kalibr | None = None

    def __post_init__(self):
        if not isfinite(self.g) or self.g <= 0:
            raise ValueError("g must be positive and finite")

    @classmethod
    def from_dict(cls, device_T_imu, accel_bias=None, gyro_bias=None, g=9.80665, kalibr=None):
        q = np.asarray(device_T_imu["xyzw"], dtype=float)
        if q.shape != (4,) or not np.isclose(np.linalg.norm(q), 1.0, atol=1e-4):
            raise ValueError("device_T_imu.xyzw must be a unit quaternion")
        mount = Pose(vector(device_T_imu["xyz_m"]), Rotation.from_quat(q))
        if kalibr is not None and (accel_bias is None or gyro_bias is None):
            raise ValueError("Kalibr requires both fixed biases")
        ba = np.zeros(3) if accel_bias is None else vector(accel_bias)
        bg = np.zeros(3) if gyro_bias is None else vector(gyro_bias)
        return cls(mount, ba, bg, g, None if kalibr is None else Kalibr(**kalibr))


class DeadReckoner:
    """Track the IMU origin in a Z-up map. Publish the reference device pose.

    The constructor receives just one initial pose. There is deliberately no
    update API accepting later positions, orientations or Tango velocities.
    """

    def __init__(
        self,
        time_ns: int,
        initial: Pose,
        calibration: Calibration,
        *,
        velocity: np.ndarray | None = None,
        stationary_s: float | None = None,
        max_gap_s: float = 0.1,
        estimate_gyro_bias: bool = False,
    ):
        if estimate_gyro_bias and (calibration.kalibr is None or stationary_s is None):
            raise ValueError("kalibr-gyro-rest requires Kalibr matrices and --stationary")
        self.estimate_gyro_bias = estimate_gyro_bias
        if (velocity is None) == (stationary_s is None):
            raise ValueError(
                "Specify either initial IMU velocity or a confirmed stationary interval"
            )
        if not isfinite(max_gap_s) or max_gap_s <= 0:
            raise ValueError("max_gap_s must be positive and finite")
        if stationary_s is not None and (not isfinite(stationary_s) or stationary_s <= 0):
            raise ValueError("stationary_s must be positive and finite")
        self.time_ns = time_ns
        self.max_gap_s = max_gap_s
        self.imu = initial.compose(calibration.device_T_imu)
        self.imu_T_device = calibration.device_T_imu.inverse()
        self.v = np.zeros(3) if velocity is None else vector(velocity)
        self.ba, self.bg = calibration.accel_bias, calibration.gyro_bias
        self.kalibr = calibration.kalibr
        self.rest_check = None
        self.gravity = np.array([0.0, 0.0, -calibration.g])
        self.previous: Imu | None = None
        self._last_rest_raw: Imu | None = None
        self.rest_end = None if stationary_s is None else time_ns + round(stationary_s * 1e9)
        self.rest_count = 0
        self.rest_mean = np.zeros(6)
        self.rest_m2 = np.zeros(6)
        self.max_dt = 0.0
        self.samples = 0

    @property
    def pose(self) -> Pose:
        return self.imu.compose(self.imu_T_device)

    def _observe_rest(self, m: Imu):
        obs = np.r_[m.force, m.omega]
        self.rest_count += 1
        delta = obs - self.rest_mean
        self.rest_mean += delta / self.rest_count
        self.rest_m2 += delta * (obs - self.rest_mean)

    def _finish_rest(self):
        if self.rest_count < 5:
            raise ValueError("Not enough IMU samples during the confirmed stop")
        sigma = np.sqrt(np.maximum(0, self.rest_m2 / self.rest_count))
        force, omega = self.rest_mean[:3], self.rest_mean[3:]
        expected = self.imu.r.inv().apply(-self.gravity)
        residual = force - expected
        fixed = self.kalibr is not None
        if (
            np.linalg.norm(sigma[:3]) > 0.5
            or np.linalg.norm(sigma[3:]) > 0.05
            or np.linalg.norm(residual if fixed else residual - self.ba) > 1.5
            or np.linalg.norm(omega if fixed else omega - self.bg) > 0.1
        ):
            raise ValueError("IMU inconsistent with rest. Check motion, units and device_T_imu")
        if fixed:
            attitude = level_with_heading(self.imu.r, force)
            self.rest_check = {
                "mean_corrected_force_m_s2": force.tolist(),
                "gravity_norm_error_m_s2": float(np.linalg.norm(force) - np.linalg.norm(expected)),
                "mean_corrected_omega_rad_s": omega.tolist(),
                "tilt_change_deg": float(
                    np.degrees(
                        np.arctan2(np.linalg.norm(np.cross(force, expected)), force @ expected)
                    )
                ),
                "leveled_map_R_imu_xyzw": attitude.as_quat().tolist(),
            }
            if self.estimate_gyro_bias:
                # omega is the corrected residual in IMU axes. Map it back to
                # the raw gyro channels; Kalibr.correct already removed A C f.
                k = self.kalibr
                self.rest_check["gyro_bias_before_rest"] = self.bg.tolist()
                self.bg = self.bg + k.M_g @ (k.C_gyro_i @ omega)
                # The last rest sample is the left endpoint of the first
                # integration step. Recalibrate it with the final gyro bias.
                assert self._last_rest_raw is not None
                self.previous = k.correct(self._last_rest_raw, self.ba, self.bg)
            # Keep the device origin fixed, including for a nonzero lever arm.
            origin = self.pose.p
            self.imu = Pose(origin - attitude.apply(self.imu_T_device.p), attitude)
        else:
            # Legacy synthetic experiments with unknown constant biases.
            self.ba = residual.copy()
            self.bg = omega.copy()
        self.rest_end = None

    def step(self, m: Imu, *, trace: list[MotionStep] | None = None) -> Pose:
        """Midpoint angular rate and specific force over the measured time step."""
        dt = (m.time_ns - self.time_ns) * 1e-9
        if dt < 0 or (dt == 0 and self.previous is not None):
            raise ValueError("IMU timestamps must increase strictly")
        if dt > self.max_gap_s + 1e-12:
            raise ValueError(f"IMU gap {dt:.6g} s exceeds {self.max_gap_s} s")
        self.max_dt = max(dt, self.max_dt)
        self.samples += 1
        if self.rest_end is not None and m.time_ns > self.rest_end:
            dt = (m.time_ns - self.rest_end) * 1e-9
            self._finish_rest()
        if self.kalibr is not None:
            if self.rest_end is not None and self.estimate_gyro_bias:
                self._last_rest_raw = m
            m = self.kalibr.correct(m, self.ba, self.bg)
        if self.rest_end is not None:
            self._observe_rest(m)
        else:
            prev = self.previous or m
            omega = 0.5 * (prev.omega + m.omega)
            force = 0.5 * (prev.force + m.force)
            if self.kalibr is None:
                omega -= self.bg
                force -= self.ba
            half = Rotation.from_rotvec(omega * (0.5 * dt))
            if trace is not None and dt > 0:
                trace.append(MotionStep(self.imu, self.v, m.time_ns, dt, half.apply(force), omega))
            mid = self.imu.r * half
            a = mid.apply(force) + self.gravity
            self.imu = Pose(self.imu.p + dt * (self.v + 0.5 * dt * a), mid * half)
            self.v = self.v + dt * a
        self.previous, self.time_ns = m, m.time_ns
        if m.time_ns == self.rest_end:
            self._finish_rest()
        return self.pose
