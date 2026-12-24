"""Train-only spatial map of field magnitude in the Tango XY plane (microtesla)."""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .magpie import Channels, Reference, header_messages, imu_sample, magnitude
from .output import staging_directory

MAG_TOPIC = "/mag_chatter_B1"


def _trial_id(name):
    # The same Talbot trial can be selected from a ZIP, a full bag, or a cache.
    stem = Path(name).stem.casefold()
    m = re.fullmatch(r"(?:magpie2dataset|talbot(?:_mag)?)_(\d+)", stem)
    return f"talbot_{int(m[1])}" if m else stem


def _first_sample(msg):
    s = imu_sample(msg, degrees=False)
    return [s.time_ns, *s.force.tolist(), *s.omega.tolist()]


def interpolate(times, values, targets, max_gap_s):
    """Interpolate scalar/vector values only inside valid brackets. Times are int ns."""
    t = np.asarray(times, dtype=np.int64)
    x = np.asarray(values, dtype=float)
    q = np.asarray(targets, dtype=np.int64)
    if not len(t) or np.any(np.diff(t) <= 0):
        raise ValueError("Expected nonempty, strictly increasing sample timestamps")
    j = np.minimum(np.searchsorted(t, q), len(t) - 1)
    i = np.where(t[j] == q, j, np.maximum(j - 1, 0))
    dt = t[j] - t[i]
    ok = (q >= t[0]) & (q <= t[-1]) & (dt <= round(max_gap_s * 1e9))
    w = (q[ok] - t[i[ok]]) / np.maximum(dt[ok], 1)
    if x.ndim == 2:
        w = w[:, None]
    return np.flatnonzero(ok), x[i[ok]] + w * (x[j[ok]] - x[i[ok]])


@dataclass(frozen=True)
class FieldModel:
    field: "MagneticMap"
    bandwidth_m: float

    def supported(self, xy, *, margin_m=0.0):
        distances, _ = self.field.tree.query(xy, k=2)
        return (distances[0] <= 3 * self.bandwidth_m - margin_m
                and distances[1] <= 5 * self.bandwidth_m - margin_m)

    def predict(self, xy):
        """Normalized Gaussian average and analytic map-frame gradient."""
        # Fix factor membership, not the neighbors. Re-evaluate the spatial
        # field at each LM iterate, including when a step crosses several cells.
        ids = self.field.tree.query_ball_point(xy, 5 * self.bandwidth_m)
        if len(ids) < 2:
            # Keep the residual defined for trial steps beyond coverage.
            # The final solution must pass supported() again.
            _, ids = self.field.tree.query(xy, k=2)
        cells = self.field.cells[ids]
        d = cells[:, :2] - xy
        h2 = self.bandwidth_m**2
        log_w = -0.5 * np.einsum("ij,ij->i", d, d) / h2
        w = np.exp(log_w - log_w.max())
        w /= w.sum()
        field = cells[:, 2]
        mean = w @ field
        return mean, (w * (field - mean)) @ d / h2


class MagneticMap:
    def __init__(self, metadata, cells):
        self.metadata = metadata
        self.cells = np.asarray(cells, dtype=float)
        if (
            self.cells.ndim != 2
            or self.cells.shape[1] != 3
            or len(self.cells) < 2
            or not np.isfinite(self.cells).all()
            or np.any(self.cells[:, 2] <= 0)
        ):
            raise ValueError("Map requires at least two finite [x, y, magnitude_uT] cells")
        if metadata["format"] != "magpie2-xy-norm-v1" or not metadata["train"]:
            raise ValueError("Unknown map format or missing training provenance")
        self.tree = cKDTree(self.cells[:, :2])

    @property
    def topic(self):
        return self.metadata["mag_topic"]

    def check_trial(self, name, channels):
        if asdict(channels) != self.metadata["channels"]:
            raise ValueError("Map and localization channels must match")
        if any(_trial_id(name) == _trial_id(r["bag"]) for r in self.metadata["train"]):
            raise ValueError(f"{name} is a training trial. Choose a disjoint test run")

    def check_first_imu(self, msg):
        first = _first_sample(msg)
        if any(first == r["first_imu"] for r in self.metadata["train"]):
            raise ValueError("First IMU sample matches a training trial (renamed bag?)")

    def save(self, path: Path):
        with staging_directory(path.parent) as stage:
            data = {"metadata": self.metadata, "cells": self.cells.tolist()}
            file = stage / path.name
            file.write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")
            file.replace(path)

    @classmethod
    def load(cls, path: Path):
        return cls(**json.loads(path.read_text(encoding="utf-8-sig")))


def build_map(
    dataset, runs, channels: Channels, *, mag_topic=MAG_TOPIC, cell_m=0.1, max_ref_gap_s=0.1
):
    """Aggregate only training data. No interpolation across Tango outages."""
    if not mag_topic.startswith("/") or mag_topic in channels.topics:
        raise ValueError("Expected a distinct absolute magnetometer topic")
    if not np.isfinite([cell_m, max_ref_gap_s]).all() or min(cell_m, max_ref_gap_s) <= 0:
        raise ValueError("Expected positive finite cell_m and max_ref_gap_s")
    train, observations = [], []
    metadata = dict(
        format="magpie2-xy-norm-v1",
        channels=asdict(channels),
        train=train,
        mag_topic=mag_topic,
        cell_m=cell_m,
        max_ref_gap_s=max_ref_gap_s,
    )
    for run in runs:
        name = dataset.resolve(run)
        truth, first = Reference(channels), None
        ts, xy, tm, field = [], [], [], []
        rows = dataset.messages(name, channels.topics | {mag_topic})
        for msg in header_messages(rows, channels, mag_topic=mag_topic):
            if msg.topic in (mag_topic, channels.map_to_start or channels.start_to_device):
                key = "mag_frame" if msg.topic == mag_topic else "map_frame"
                frame = msg.data.header.frame_id
                if metadata.setdefault(key, frame) != frame:
                    raise ValueError(f"Inconsistent {key} in training data")
            if msg.topic == channels.imu:
                if first is None:
                    first = _first_sample(msg)
                continue
            if msg.topic == mag_topic:
                tm.append(msg.time_ns)
                field.append(magnitude(msg))
            elif (p := truth.observe(msg)) is not None:
                ts.append(msg.time_ns)
                xy.append(p.p[:2])
        if not tm or not ts:
            raise ValueError(f"{name}: missing {mag_topic} or map-frame poses")
        if any(_trial_id(name) == _trial_id(r["bag"]) or first == r["first_imu"] for r in train):
            raise ValueError(f"Duplicate training trial: {name}")
        ids, positions = interpolate(ts, xy, tm, max_ref_gap_s)
        if not len(ids):
            raise ValueError(f"{name}: no magnetic observations matched to training poses")
        observations.append(np.column_stack((positions, np.asarray(field)[ids])))
        train.append(dict(bag=name, first_imu=first, magnetic_count=len(tm), matched=len(ids)))
    if not observations:
        raise ValueError("Specify at least one training run")
    samples = np.vstack(observations)
    bins = np.floor(samples[:, :2] / cell_m)
    _, ids, counts = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
    cells = np.zeros((len(counts), 3))
    np.add.at(cells, ids.ravel(), samples)
    metadata["cell_count"] = len(counts)
    return MagneticMap(metadata, cells / counts[:, None])
