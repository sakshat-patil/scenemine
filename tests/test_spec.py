import pytest

from scenemine.spec import ScenarioSpec


def make(require):
    return ScenarioSpec.from_dict({"id": "x", "description": "d", "require": require})


def test_string_and_range_compile():
    s = make({"actor_category": "human.pedestrian", "min_actor_speed_mps": 0.5,
              "ego_speed_mps": [0, 12]})
    sql = s.where_clause()
    assert "actor_category = 'human.pedestrian'" in sql
    assert "actor_speed_mps >= 0.5" in sql
    assert "ego_speed_mps BETWEEN 0.0 AND 12.0" in sql


def test_unknown_field_rejected():
    with pytest.raises(ValueError, match="unknown field"):
        make({"drop_table": 1})


def test_type_mismatch_rejected():
    with pytest.raises(ValueError, match="is string"):
        make({"ego_maneuver": 3})


def test_sql_injection_rejected():
    with pytest.raises(ValueError, match="unsafe"):
        make({"actor_category": "x' OR '1'='1"})


def test_empty_require_is_true():
    assert make({}).where_clause() == "TRUE"
