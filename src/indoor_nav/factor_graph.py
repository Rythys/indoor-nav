"""GTSAM batch smoothing. Inputs are inertial intervals and independent field readings."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .magnetic import FieldModel, MagneticMap, interpolate
from .motion import DeadReckoner, MotionStep, Pose

try:
    import gtsam as g
    from gtsam.symbol_shorthand import B, V, X
except ImportError as exc:
    raise ImportError("GTSAM 4.3 is required for the graph. Use pixi run indoor-nav graph") from exc


def _pose(p: Pose):
    return g.Pose3(g.Rot3(p.r.as_matrix()), p.p)


def _device(p, lever, nominal):
    q = Rotation.from_matrix(p.rotation().matrix()).as_quat()
    # Keep the same quaternion branch as the continuous IMU integration.
    if q @ nominal.r.as_quat() < 0:
        q = -q
    return Pose(p.transformFrom(lever.p), Rotation.from_quat(q) * lever.r)


def field_residual(pose, lever, field: FieldModel, observed, jacobians=None):
    """Scalar residual at the device origin. GTSAM differentiates in local SE(3)."""
    H = None if jacobians is None else np.empty((3, 6), order="F")
    xy = pose.transformFrom(lever, H)[:2]
    mean, gradient = field.predict(xy)
    if H is not None:
        jacobians[0] = (gradient @ H[:2]).reshape(1, 6)
    return np.array([mean - observed])


def _field_factor(key, noise, lever, field, observed):
    def error(_factor, values, jacobians):
        return field_residual(values.atPose3(key), lever, field, observed, jacobians)

    return g.CustomFactor(noise, [key], error)


# Nominal B1 values for configs without a calibrated noise block.
_DEFAULT_NOISE = dict(
    accelerometer_noise_density=0.0090815,
    gyroscope_noise_density=0.00045426,
    accelerometer_random_walk=0.00068738,
    gyroscope_random_walk=1.7804e-5,
)


@dataclass(frozen=True)
class FactorGraph:
    field: MagneticMap | None  # None selects an explicit IMU-only control.
    bandwidth_m: float = 0.25
    mag_sigma_ut: float = 1.0
    mag_interval_s: float = 0.1
    max_mag_gap_s: float = 0.05
    max_iterations: int = 1000
    accel_bias_sigma: float = 0.03
    gyro_bias_sigma: float = 0.001
    initial_margin_m: float = 0.0

    def __post_init__(self):
        if not 0 <= self.initial_margin_m < 3 * self.bandwidth_m:
            raise ValueError("Initial margin must be nonnegative and below three bandwidths")
        scales = [
            self.bandwidth_m,
            self.mag_sigma_ut,
            self.mag_interval_s,
            self.max_mag_gap_s,
            self.accel_bias_sigma,
            self.gyro_bias_sigma,
        ]
        if not np.isfinite(scales).all() or min(scales) <= 0 or self.max_iterations < 1:
            raise ValueError("Graph scales and iteration limit must be positive and finite")

    def _add_field(self, graph, initial, times, lever, magnetic):
        if self.field is None:
            return [], {"mode": "imu_only"}
        if not magnetic:
            raise ValueError(f"No {self.field.topic} measurements. Check the selected bag/topics")
        tm, field = zip(*magnetic)
        ids, measurements = interpolate(tm, field, times, self.max_mag_gap_s)
        if not len(ids):
            raise ValueError("No magnetic samples synchronized with the moving IMU")
        noise = g.noiseModel.Robust.Create(
            g.noiseModel.mEstimator.Huber.Create(1.345),
            g.noiseModel.Isotropic.Sigma(1, self.mag_sigma_ut),
        )
        model = FieldModel(self.field, self.bandwidth_m)
        used = []
        selected = 0
        next_ns = times[0]
        for j, measurement in zip(ids, measurements):
            if times[j] < next_ns:
                continue
            next_ns = times[j] + round(self.mag_interval_s * 1e9)
            selected += 1
            key = X(int(j) + 1)
            xy = initial.atPose3(key).transformFrom(lever)[:2]
            if model.supported(xy, margin_m=self.initial_margin_m):
                graph.add(_field_factor(key, noise, lever, model, measurement))
                used.append(key)
        return used, dict(
            mode="magnetic" if used else "outside_map",
            map=self.field.metadata,
            samples=len(tm),
            synchronized=len(ids),
            selected=selected,
            outside_map=selected - len(used),
            initial_margin_m=self.initial_margin_m,
            bandwidth_m=self.bandwidth_m,
            mag_sigma_ut=self.mag_sigma_ut,
            mag_interval_s=self.mag_interval_s,
            max_mag_gap_s=self.max_mag_gap_s,
        )

    def smooth(self, trace: list[MotionStep], model: DeadReckoner, magnetic):
        if not trace:
            raise ValueError("Graph needs an IMU interval after initialization")
        graph, initial = g.NonlinearFactorGraph(), g.Values()
        noise = _DEFAULT_NOISE if model.kalibr is None else model.kalibr.noise
        params = g.PreintegrationParams.MakeSharedU(float(-model.gravity[2]))
        params.setAccelerometerCovariance(np.eye(3) * noise["accelerometer_noise_density"] ** 2)
        params.setGyroscopeCovariance(np.eye(3) * noise["gyroscope_noise_density"] ** 2)
        params.setIntegrationCovariance(np.eye(3) * 1e-8)
        rw = np.repeat([noise["accelerometer_random_walk"], noise["gyroscope_random_walk"]], 3)
        bias = g.imuBias.ConstantBias()  # residual bias after baseline calibration
        bias_prior = np.repeat([self.accel_bias_sigma, self.gyro_bias_sigma], 3)
        graph.add(g.PriorFactorConstantBias(B(0), bias, g.noiseModel.Diagonal.Sigmas(bias_prior)))
        graph.addPriorPose3(X(0), _pose(trace[0].start), g.noiseModel.Isotropic.Sigma(6, 1e-6))
        graph.addPriorVector(V(0), trace[0].velocity, g.noiseModel.Isotropic.Sigma(3, 1e-6))
        times = []
        for i, step in enumerate(trace):
            initial.insert(X(i), _pose(step.start))
            initial.insert(V(i), step.velocity)
            initial.insert(B(i), bias)
            # One node per moving IMU sample keeps the exact baseline TUM grid.
            # GTSAM uses the left attitude, hence the half-step rotation in motion.py.
            pim = g.PreintegratedImuMeasurements(params, bias)
            pim.integrateMeasurement(step.force_left, step.omega, step.dt)
            graph.add(g.ImuFactor(X(i), V(i), X(i + 1), V(i + 1), B(i), pim))
            if i + 1 < len(trace):
                walk = g.noiseModel.Diagonal.Sigmas(rw * np.sqrt(step.dt))
                graph.add(g.BetweenFactorConstantBias(B(i), B(i + 1), bias, walk))
            times.append(step.end_ns)
        n = len(trace)
        initial.insert(X(n), _pose(model.imu))
        initial.insert(V(n), model.v)
        lever = model.imu_T_device
        keys, info = self._add_field(graph, initial, times, lever.p, magnetic)
        lm = g.LevenbergMarquardtParams()
        lm.setMaxIterations(self.max_iterations)
        lm.setUseFixedLambdaFactor(False)
        lm.setRelativeErrorTol(1e-4)
        lm.setErrorTol(1e-12)
        optimizer = g.LevenbergMarquardtOptimizer(graph, initial, lm)
        before = graph.error(initial)
        result = optimizer.optimize()
        after = graph.error(result)
        if not np.isfinite([before, after]).all() or after > before + 1e-9:
            raise ValueError("Invalid graph cost. Check calibration, clocks and noise")
        poses = [
            _device(result.atPose3(X(i)), lever, trace[i].start if i < n else model.imu)
            for i in range(1, n + 1)
        ]
        if keys:
            field = FieldModel(self.field, self.bandwidth_m)
            if any(not field.supported(result.atPose3(k).transformFrom(lever.p)[:2]) for k in keys):
                raise ValueError("Optimized magnetic factors left map coverage")
        info.update(
            solver="GTSAM Levenberg-Marquardt",
            states=n + 1,
            imu_factors=n,
            magnetic_factors=len(keys),
            iterations=optimizer.iterations(),
            iteration_limit_reached=optimizer.iterations() >= self.max_iterations,
            relative_error_tol=lm.getRelativeErrorTol(),
            max_iterations=self.max_iterations,
            cost_initial=before,
            cost_final=after,
            imu_noise=noise,
            residual_bias_prior_sigma=bias_prior.tolist(),
            last_residual_bias=result.atConstantBias(B(n - 1)).vector().tolist(),
        )
        return poses, info
