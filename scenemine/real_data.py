"""Ingest official nuScenes and CAN-bus expansion JSON into SceneMine's canonical schema.

The adapter deliberately does not depend on the nuScenes SDK. It reads the released JSON
tables directly, validates the source fields, and records every derived field in code:
actor speed is finite-difference speed along an instance's annotation chain, distance is
the 3-D distance from the annotation center to the LIDAR_TOP ego pose, and CAN speed/yaw
rate come from the pose message's ``vel``/``rotation_rate`` vectors. CAN has no native
maneuver label, so ``ego_maneuver`` is null unless a caller supplies a derived rule.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        value = json.load(f)
    if not isinstance(value, list):
        raise ValueError(f"expected a JSON list in {path}")
    return value


def _table(root: Path, version: str, name: str) -> list[dict[str, Any]]:
    path = root / version / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return _load(path)


def _require(records: list[dict[str, Any]], fields: set[str], label: str) -> None:
    if not records:
        raise ValueError(f"{label} is empty")
    missing = fields - set(records[0])
    if missing:
        raise ValueError(f"{label} missing fields: {sorted(missing)}")


def load_real_rows(dataroot: str | Path, version: str = "v1.0-trainval", can_message: str = "pose") -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return canonical annotation and CAN rows for the official dataset layout."""
    root = Path(dataroot)
    scenes = _table(root, version, "scene")
    samples = _table(root, version, "sample")
    annotations = _table(root, version, "sample_annotation")
    sample_data = _table(root, version, "sample_data")
    ego_poses = {r["token"]: r for r in _table(root, version, "ego_pose")}
    logs = {r["token"]: r for r in _table(root, version, "log")}
    categories = {r["token"]: r["name"] for r in _table(root, version, "category")}
    for rows, fields, label in [
        (scenes, {"token", "name", "log_token"}, "scene"),
        (samples, {"token", "timestamp", "scene_token"}, "sample"),
        (annotations, {"token", "sample_token", "instance_token", "category_token", "translation", "prev", "next"}, "sample_annotation"),
        (sample_data, {"sample_token", "ego_pose_token", "filename", "channel", "is_key_frame", "timestamp"}, "sample_data"),
    ]:
        _require(rows, fields, label)

    scene_by_token = {r["token"]: r for r in scenes}
    sample_by_token = {r["token"]: r for r in samples}
    lidar_pose = {(r["sample_token"], r["channel"]): r for r in sample_data if r["channel"] == "LIDAR_TOP"}
    ann_by_token = {r["token"]: r for r in annotations}
    rows: list[dict[str, Any]] = []
    for ann in annotations:
        sample = sample_by_token[ann["sample_token"]]
        scene = scene_by_token[sample["scene_token"]]
        pose_row = lidar_pose.get((sample["token"], "LIDAR_TOP"))
        if pose_row is None:
            raise ValueError(f"sample {sample['token']} has no LIDAR_TOP sample_data")
        pose = ego_poses[pose_row["ego_pose_token"]]
        prev = ann_by_token.get(ann["prev"])
        next_ = ann_by_token.get(ann["next"])
        neighbor = next_ or prev
        speed = 0.0
        if neighbor is not None:
            other_sample = sample_by_token[neighbor["sample_token"]]
            dt = abs(other_sample["timestamp"] - sample["timestamp"]) / 1_000_000.0
            if dt > 0:
                speed = math.dist(ann["translation"], neighbor["translation"]) / dt
        distance = math.dist(ann["translation"], pose["translation"])
        rows.append({
            "scene_token": scene["token"], "sample_token": sample["token"],
            "drive_id": scene["log_token"], "ts": sample["timestamp"],
            "actor_token": ann["instance_token"],
            "actor_category": ann.get("category_name") or categories.get(ann.get("category_token"), ""),
            "actor_speed_mps": speed, "distance_m": distance,
        })

    can_rows: list[dict[str, Any]] = []
    can_root = root / "can_bus"
    for scene in scenes:
        path = can_root / f"{scene['name']}_{can_message}.json"
        if not path.exists():
            continue
        messages = _load(path)
        _require(messages, {"utime", "vel", "rotation_rate"}, f"CAN {path.name}")
        for msg in messages:
            vel = msg["vel"]
            rate = msg["rotation_rate"]
            can_rows.append({
                "drive_id": scene["log_token"], "ts": msg["utime"],
                "ego_speed_mps": math.hypot(float(vel[0]), float(vel[1])),
                "ego_yaw_rate": float(rate[2]), "ego_maneuver": None,
            })
    if not can_rows:
        raise ValueError(f"no CAN {can_message!r} messages found under {can_root}")
    return rows, can_rows


def write_real_parquet(dataroot: str | Path, annotations_out: str | Path, canbus_out: str | Path,
                       version: str = "v1.0-trainval", can_message: str = "pose") -> tuple[int, int]:
    """Ingest and write the two canonical parquet datasets; returns row counts."""
    import pandas as pd

    annotations, can_rows = load_real_rows(dataroot, version, can_message)
    pd.DataFrame(annotations).to_parquet(annotations_out, index=False)
    pd.DataFrame(can_rows).to_parquet(canbus_out, index=False)
    return len(annotations), len(can_rows)
