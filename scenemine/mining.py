"""Spark stage: join annotations with CAN-bus logs, then keep scenes matching each spec.

Inputs (parquet directories, one row per actor per sample):
  annotations: scene_token, sample_token, drive_id, ts, actor_category, actor_speed_mps, distance_m
  canbus:      drive_id, ts, ego_speed_mps, ego_yaw_rate, ego_maneuver
Output: candidate table (scenario_id, scene_token, drive_id, ts, n_actors, score).
"""
from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from scenemine.spec import ScenarioSpec


def get_spark(app: str = "scenemine", master: str = "local[*]") -> SparkSession:
    return (
        SparkSession.builder.appName(app).master(master)
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )


def join_annotations_canbus(ann: DataFrame, canbus: DataFrame) -> DataFrame:
    """Attach the nearest CAN-bus sample (<= 0.5 s earlier) to each annotated actor row."""
    required_ann = {"scene_token", "sample_token", "drive_id", "ts", "actor_category", "actor_speed_mps", "distance_m"}
    required_can = {"drive_id", "ts", "ego_speed_mps", "ego_yaw_rate", "ego_maneuver"}
    missing_ann = required_ann - set(ann.columns)
    missing_can = required_can - set(canbus.columns)
    if missing_ann or missing_can:
        raise ValueError(f"canonical schema mismatch: annotations missing {sorted(missing_ann)}, canbus missing {sorted(missing_can)}")
    c = canbus.select(
        F.col("drive_id"),
        F.col("ts").alias("can_ts"),
        "ego_speed_mps",
        "ego_yaw_rate",
        "ego_maneuver",
    )
    joined = (
        ann.alias("a")
        .join(c.alias("c"), on="drive_id", how="inner")
        .where((F.col("a.ts") >= F.col("c.can_ts")) & (F.col("a.ts") - F.col("c.can_ts") <= 500_000))
    )
    # Keep the most recent CAN sample per annotation row.
    from pyspark.sql.window import Window

    actor_key = "a.actor_token" if "actor_token" in ann.columns else "a.actor_category"
    w = Window.partitionBy("a.scene_token", "a.sample_token", actor_key, "a.ts").orderBy(
        F.col("c.can_ts").desc()
    )
    return (
        joined.withColumn("rn", F.row_number().over(w))
        .where("rn = 1")
        .select(
            F.col("a.scene_token").alias("scene_token"),
            F.col("a.sample_token").alias("sample_token"),
            F.col("a.drive_id").alias("drive_id"),
            F.col("a.ts").alias("ts"),
            F.col("a.actor_category").alias("actor_category"),
            F.col("a.actor_token").alias("actor_token") if "actor_token" in ann.columns else F.lit(None).cast("string").alias("actor_token"),
            F.col("a.actor_speed_mps").alias("actor_speed_mps"),
            F.col("a.distance_m").alias("distance_m"),
            "ego_speed_mps",
            "ego_yaw_rate",
            "ego_maneuver",
        )
    )


def mine_spec(joined: DataFrame, spec: ScenarioSpec) -> DataFrame:
    """Return one row per scene that satisfies the spec, with the matching sample count."""
    matched = joined.where(spec.where_clause())
    return (
        matched.groupBy("scene_token", "drive_id")
        .agg(
            F.countDistinct("sample_token").alias("n_samples"),
            F.countDistinct("actor_category").alias("n_actor_types"),
            F.min("ts").alias("first_ts"),
        )
        .where(F.col("n_samples") >= spec.min_actors)
        .withColumn("scenario_id", F.lit(spec.id))
        .withColumn("score", F.col("n_samples").cast("double"))
    )


def run_mining(
    annotations_path: str | Path,
    canbus_path: str | Path,
    specs: list[ScenarioSpec],
    out_path: str | Path,
    spark: SparkSession | None = None,
) -> int:
    spark = spark or get_spark()
    ann = spark.read.parquet(str(annotations_path))
    can = spark.read.parquet(str(canbus_path))
    joined = join_annotations_canbus(ann, can).cache()
    result: DataFrame | None = None
    for spec in specs:
        part = mine_spec(joined, spec)
        result = part if result is None else result.unionByName(part)
    if result is None:
        raise ValueError("no specs given")
    result.write.mode("overwrite").parquet(str(out_path))
    return result.count()
