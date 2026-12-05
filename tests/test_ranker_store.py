import pytest

from scenemine.evaluate import precision
from scenemine.filters import parse_vlm_json
from scenemine.ranker import TriageRanker
from scenemine.store import Store


def test_precision_only_counts_flagged():
    rep = precision({"a": True, "b": True, "c": False}, {"a": True, "b": False, "c": True}, "vlm")
    assert rep.flagged == 2 and rep.true_positives == 1 and rep.precision == 0.5


def test_precision_none_when_nothing_flagged():
    assert precision({"a": False}, {"a": True}, "clip").precision is None


def test_parse_vlm_json_tolerates_prose():
    assert parse_vlm_json('Sure: {"match": true, "reason": "ok"}') == (True, "ok")
    assert parse_vlm_json("no json")[0] is False


def test_ranker_needs_both_classes():
    with pytest.raises(ValueError):
        TriageRanker().fit([{"n_samples": 1}], [1])


def test_ranker_cold_start_uses_mining_score():
    s = TriageRanker().score([{"n_samples": 3}, {"n_samples": 1}])
    assert list(s) == [3.0, 1.0]


def test_store_label_roundtrip(tmp_path):
    st = Store(tmp_path / "t.sqlite")
    st.upsert_scenes([{"scene_token": "s1", "scenario_id": "x", "drive_id": "d",
                       "n_samples": 2, "n_actor_types": 1, "ego_speed_mps": 3.0,
                       "ego_yaw_rate": 0.1, "clip_score": None, "vlm_match": None,
                       "vlm_reason": None, "frame_path": None}])
    assert len(st.unlabeled("x")) == 1
    st.label("s1", "x", True)
    assert st.unlabeled("x") == []
    assert st.labeled("x")[0]["accepted"] == 1
    assert st.stats()[0]["accepted"] == 1
