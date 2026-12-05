import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from scenemine.api import create_app  # noqa: E402
from scenemine.store import Store  # noqa: E402


def test_queue_label_retrain(tmp_path):
    db = tmp_path / "a.sqlite"
    st = Store(db)
    st.upsert_scenes([
        {"scene_token": f"s{i}", "scenario_id": "x", "drive_id": "d", "n_samples": i,
         "n_actor_types": 1, "ego_speed_mps": 1.0, "ego_yaw_rate": 0.0, "clip_score": None,
         "vlm_match": None, "vlm_reason": None, "frame_path": None} for i in range(1, 5)])
    client = TestClient(create_app(str(db)))
    q = client.get("/api/queue/x").json()
    assert [r["scene_token"] for r in q][0] == "s4"  # cold start: highest mining score first
    for r in q[:2]:
        assert client.post("/api/labels", json={"scene_token": r["scene_token"],
                                                 "scenario_id": "x", "accepted": True}).status_code == 200
    assert client.post("/api/labels", json={"scene_token": q[2]["scene_token"],
                                             "scenario_id": "x", "accepted": False}).status_code == 200
    assert client.post("/api/retrain/x").status_code == 200
    assert client.get("/api/queue/x").json()[0]["scene_token"] in {"s1", "s2"}
