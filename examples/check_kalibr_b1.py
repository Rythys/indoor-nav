"""Verify the frozen JSON against the original MagPIE2 Quick Start archive (offline)."""

import hashlib
import json
import re
import zlib
from pathlib import Path
from zipfile import ZipFile

import yaml

BASE = "Quick_Start_Results/IMU_Extrinsic_Kalibr_Results/magpie2Dataset_000-"
# The signed ticks and PDF drawing commands below apply to this exact report.
REPORT_SHA = "1e00d0a497251de4ed879d8ad344ca053d35a9f58c69d28f242ae7db0407931f"


def biases(pdf):
    if hashlib.sha256(pdf).hexdigest() != REPORT_SHA:
        raise ValueError("Unexpected report. Check pages and tick labels before extracting.")
    values = {}
    for match in re.finditer(rb"\bstream\r?\n", pdf):
        try:
            page = zlib.decompress(pdf[match.end() :]).decode("latin-1")
        except zlib.error:
            continue
        if "imu1: estimated accelerometer bias" in page:
            key, low, step, digits = "accel_bias", (0.10, -0.14, -0.02), 0.02, 8
        elif "imu1: estimated gyro bias" in page:
            key, low, step, digits = "gyro_bias", (-0.009, -0.004, -0.007), 0.0005, 10
        else:
            continue
        # The minus signs are vector glyphs. Read signed labels visually, not via pdftotext.
        grid = re.findall(r"0.6901960784 G /DeviceRGB cs\s+57.6 ([\d.]+) m\s+414.72 \1 l", page)
        starts = re.findall(r"0 0\s+1 RG\s+/DeviceRGB cs\s+73.832727 ([\d.]+) m", page)
        if len(grid) != 6 or len(starts) != 3:
            raise ValueError("Expected two grid lines and one blue curve per axis")
        values[key] = []
        for i, y in enumerate(starts):
            bottom, top = map(float, grid[2 * i : 2 * i + 2])
            values[key].append(round(low[i] + step * (float(y) - bottom) / (top - bottom), digits))
    if len(values) != 2:
        raise ValueError("Missing imu1 bias plots")
    return values


def extract():
    with ZipFile("../Quick_Start_Results.zip") as archive:
        imu = yaml.safe_load(archive.read(BASE + "imu.yaml"))["imu1"]
        fixed = biases(archive.read(BASE + "report-imucam.pdf"))
    if imu["rostopic"] != "/imu_chatter_B1" or imu["model"] != "scale-misalignment":
        raise ValueError("Unexpected imu1 model")
    if imu["time_offset"] != 0:
        raise ValueError("Nonzero IMU time offset")
    gyro = imu["gyroscopes"]
    noise = {k: v for k, v in imu.items() if k.endswith(("_noise_density", "_random_walk"))}
    fixed["kalibr"] = dict(
        rostopic=imu["rostopic"],
        update_rate=imu["update_rate"],
        M_a=imu["accelerometers"]["M"],
        M_g=gyro["M"],
        C_gyro_i=gyro["C_gyro_i"],
        A=gyro["A"],
        noise=noise,
    )
    return fixed


if __name__ == "__main__":
    config = json.loads(Path("configs/talbot_b1_approx.json").read_text())
    for name, value in extract().items():
        if config.get(name) != value:
            raise ValueError(f"{name} differs from Kalibr: expected {value}")
        print(name, value)
