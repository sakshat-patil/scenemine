import json

from scenemine.real_data import load_real_rows


def test_load_real_rows_maps_official_fields(tmp_path):
    version = "v1.0-mini"
    root = tmp_path / version
    root.mkdir(parents=True)
    def write(name, rows):
        (root / f"{name}.json").write_text(json.dumps(rows))
    write("scene", [{"token": "scene-token", "name": "scene-0001", "log_token": "log-token"}])
    write("sample", [{"token": "sample-token", "timestamp": 1_000_000, "scene_token": "scene-token"}])
    write("sample_annotation", [{
        "token": "ann-token", "sample_token": "sample-token", "instance_token": "instance-token",
        "category_token": "cat-token", "translation": [3, 4, 0], "prev": "", "next": "",
    }])
    write("sample_data", [{
        "sample_token": "sample-token", "ego_pose_token": "pose-token", "filename": "x.jpg",
        "channel": "LIDAR_TOP", "is_key_frame": True, "timestamp": 1_000_000,
    }])
    write("ego_pose", [{"token": "pose-token", "translation": [0, 0, 0]}])
    write("log", [{"token": "log-token"}])
    write("category", [{"token": "cat-token", "name": "vehicle.bicycle"}])
    can = tmp_path / "can_bus"
    can.mkdir()
    (can / "scene-0001_pose.json").write_text(json.dumps([{
        "utime": 1_000_000, "vel": [3, 4, 0], "rotation_rate": [0, 0, 0.2],
    }]))

    annotations, can_rows = load_real_rows(tmp_path, version)
    assert annotations[0]["actor_category"] == "vehicle.bicycle"
    assert annotations[0]["ts"] == 1_000_000
    assert annotations[0]["distance_m"] == 5.0
    assert can_rows[0]["ego_speed_mps"] == 5.0
    assert can_rows[0]["ego_yaw_rate"] == 0.2
    assert can_rows[0]["ego_maneuver"] is None
