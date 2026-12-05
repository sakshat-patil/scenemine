"""Writes a SYNTHETIC nuScenes/CAN-bus-shaped dataset for smoke tests. Not real driving data."""
import random
import sys
from pathlib import Path

import pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/sample")
out.mkdir(parents=True, exist_ok=True)
rng = random.Random(7)
cats = ["vehicle.car", "human.pedestrian.adult", "vehicle.bicycle"]
ann, can = [], []
for d in range(20):
    drive = f"drive_{d:03d}"
    for s in range(60):
        ts = s * 500_000
        ego = rng.uniform(0, 14)
        yaw = rng.uniform(-0.6, 0.6)
        man = "left_turn" if rng.random() < 0.15 else "straight"
        can.append(dict(drive_id=drive, ts=ts, ego_speed_mps=ego, ego_yaw_rate=yaw, ego_maneuver=man))
        for a in range(rng.randint(0, 3)):
            ann.append(dict(
                scene_token=f"scene_{d:03d}_{s // 20}",
                sample_token=f"{drive}_{s}",
                drive_id=drive,
                ts=ts + 10_000,
                actor_category=rng.choice(cats),
                actor_speed_mps=rng.uniform(0, 3),
                distance_m=rng.uniform(2, 60),
            ))
pd.DataFrame(ann).to_parquet(out / "annotations.parquet", index=False)
pd.DataFrame(can).to_parquet(out / "canbus.parquet", index=False)
print(f"wrote {len(ann)} annotation rows and {len(can)} CAN rows to {out}")
