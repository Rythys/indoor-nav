"""Post-hoc only. Compare the measured norm and mapped value at Tango XY."""

import csv
import json
from pathlib import Path
import numpy as np
from indoor_nav.dataset import Dataset
from indoor_nav.magpie import Channels, Reference, header_messages
from indoor_nav.magnetic import FieldModel, MagneticMap, MAG_TOPIC, interpolate

root = Path("results/ugv_real")
b1 = json.loads(Path("configs/ugv_magnetometer_b1.json").read_text())["boards"]["B1"]
M, bias = np.array(b1["M"]), np.array(b1["bias"])
ch = Channels()
rows = []
for i in [57, 58, 54, 45]:
    src = Path(f"data/survey/talbot_{i}.bag")
    if not src.exists():
        continue
    train = 47 if i in (57, 58) else 48
    ts, xy, tm, v = [], [], [], []
    ref = Reference(ch)
    with Dataset(src) as ds:
        for msg in header_messages(
            ds.messages(None, ch.topics | {MAG_TOPIC}), ch, mag_topic=MAG_TOPIC
        ):
            if msg.topic == MAG_TOPIC:
                m = msg.data.magnetic_field
                tm.append(msg.time_ns)
                v.append([m.x, m.y, m.z])
            elif (p := ref.observe(msg)) is not None:
                ts.append(msg.time_ns)
                xy.append(p.p[:2])
    ids, points = interpolate(ts, xy, tm, 0.1)
    # Thin to 10 Hz, independent of the optimizer's selected factors.
    times = np.array(tm)[ids]
    keep = np.unique((times - times[0]) // 100000000, return_index=True)[1]
    samples = np.asarray(v)[ids[keep]]
    for mode, X in [("raw", samples), ("corrected", (samples - bias) @ M.T)]:
        model = FieldModel(MagneticMap.load(root / f"map_{train}_{mode}.json"), 0.25)
        errors = np.array(
            [
                model.predict(q)[0] - np.linalg.norm(m)
                for q, m in zip(points[keep], X)
                if model.supported(q)
            ]
        )
        if len(errors):
            rows.append(
                [
                    i,
                    train,
                    mode,
                    len(errors),
                    len(keep),
                    errors.mean(),
                    np.abs(errors).mean(),
                    np.sqrt(np.mean(errors**2)),
                ]
            )
            print(i, mode, len(errors), len(keep), np.round(rows[-1][-3:], 3))
with (root / "field_check.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        ["test", "train", "mode", "covered", "sampled", "mean_signed_uT", "mae_uT", "rmse_uT"]
    )
    w.writerows(rows)
