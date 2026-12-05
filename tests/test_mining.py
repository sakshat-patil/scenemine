import pytest

pyspark = pytest.importorskip("pyspark")

from scenemine.mining import get_spark, join_annotations_canbus, mine_spec  # noqa: E402
from scenemine.spec import ScenarioSpec  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    s = get_spark("test", "local[1]")
    yield s
    s.stop()


def test_join_and_mine(spark):
    ann = spark.createDataFrame(
        [("sc1", "t1", "d1", 10_000, "human.pedestrian.adult", 1.2, 5.0),
         ("sc1", "t2", "d1", 510_000, "vehicle.car", 0.0, 40.0)],
        "scene_token string, sample_token string, drive_id string, ts long, "
        "actor_category string, actor_speed_mps double, distance_m double")
    can = spark.createDataFrame(
        [("d1", 0, 8.0, 0.1, "left_turn"), ("d1", 500_000, 9.0, 0.2, "left_turn")],
        "drive_id string, ts long, ego_speed_mps double, ego_yaw_rate double, ego_maneuver string")
    joined = join_annotations_canbus(ann, can)
    assert joined.count() == 2
    spec = ScenarioSpec.from_dict({"id": "ped", "description": "d",
                                   "require": {"actor_category": "human.pedestrian.adult",
                                               "ego_maneuver": "left_turn"}})
    rows = mine_spec(joined, spec).collect()
    assert len(rows) == 1 and rows[0]["n_samples"] == 1


def test_join_requires_canonical_schema(spark):
    ann = spark.createDataFrame([("sc1",)], "scene_token string")
    can = spark.createDataFrame([("d1",)], "drive_id string")
    with pytest.raises(ValueError, match="canonical schema mismatch"):
        join_annotations_canbus(ann, can)


def test_join_keeps_same_category_actors_distinct(spark):
    ann = spark.createDataFrame(
        [("sc1", "t1", "d1", 10_000, "i1", "vehicle.car", 1.0, 5.0),
         ("sc1", "t1", "d1", 10_000, "i2", "vehicle.car", 1.0, 6.0)],
        "scene_token string, sample_token string, drive_id string, ts long, actor_token string, "
        "actor_category string, actor_speed_mps double, distance_m double")
    can = spark.createDataFrame(
        [("d1", 0, 8.0, 0.1, None)],
        "drive_id string, ts long, ego_speed_mps double, ego_yaw_rate double, ego_maneuver string")
    assert join_annotations_canbus(ann, can).count() == 2
