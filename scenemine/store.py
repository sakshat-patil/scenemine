"""SQLite store for candidates and human labels (the triage queue and the curated dataset)."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS scenes (
    scene_token TEXT NOT NULL,
    scenario_id TEXT NOT NULL,
    drive_id TEXT,
    n_samples INTEGER,
    n_actor_types INTEGER,
    ego_speed_mps REAL,
    ego_yaw_rate REAL,
    clip_score REAL,
    vlm_match INTEGER,
    vlm_reason TEXT,
    frame_path TEXT,
    PRIMARY KEY (scene_token, scenario_id)
);
CREATE TABLE IF NOT EXISTS labels (
    scene_token TEXT NOT NULL,
    scenario_id TEXT NOT NULL,
    accepted INTEGER NOT NULL CHECK (accepted IN (0, 1)),
    labeled_at TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (scene_token, scenario_id)
);
"""


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        with self.conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.path)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        finally:
            c.close()

    def upsert_scenes(self, rows: list[dict]) -> None:
        with self.conn() as c:
            c.executemany(
                """INSERT INTO scenes (scene_token, scenario_id, drive_id, n_samples, n_actor_types,
                       ego_speed_mps, ego_yaw_rate, clip_score, vlm_match, vlm_reason, frame_path)
                   VALUES (:scene_token, :scenario_id, :drive_id, :n_samples, :n_actor_types,
                       :ego_speed_mps, :ego_yaw_rate, :clip_score, :vlm_match, :vlm_reason, :frame_path)
                   ON CONFLICT(scene_token, scenario_id) DO UPDATE SET
                       clip_score=excluded.clip_score, vlm_match=excluded.vlm_match,
                       vlm_reason=excluded.vlm_reason, frame_path=excluded.frame_path""",
                rows,
            )

    def label(self, scene_token: str, scenario_id: str, accepted: bool) -> None:
        with self.conn() as c:
            c.execute(
                """INSERT INTO labels (scene_token, scenario_id, accepted) VALUES (?, ?, ?)
                   ON CONFLICT(scene_token, scenario_id) DO UPDATE SET accepted=excluded.accepted,
                   labeled_at=CURRENT_TIMESTAMP""",
                (scene_token, scenario_id, int(accepted)),
            )

    def unlabeled(self, scenario_id: str, limit: int = 50) -> list[dict]:
        with self.conn() as c:
            rows = c.execute(
                """SELECT s.* FROM scenes s LEFT JOIN labels l
                   ON l.scene_token = s.scene_token AND l.scenario_id = s.scenario_id
                   WHERE s.scenario_id = ? AND l.scene_token IS NULL""",
                (scenario_id,),
            ).fetchall()
        return [dict(r) for r in rows][:limit]

    def labeled(self, scenario_id: str | None = None) -> list[dict]:
        q = """SELECT s.*, l.accepted FROM scenes s JOIN labels l
               ON l.scene_token = s.scene_token AND l.scenario_id = s.scenario_id"""
        args: tuple = ()
        if scenario_id:
            q += " WHERE s.scenario_id = ?"
            args = (scenario_id,)
        with self.conn() as c:
            return [dict(r) for r in c.execute(q, args).fetchall()]

    def stats(self) -> list[dict]:
        with self.conn() as c:
            rows = c.execute(
                """SELECT s.scenario_id,
                          COUNT(DISTINCT s.scene_token) AS candidates,
                          COUNT(l.scene_token) AS labeled,
                          SUM(CASE WHEN l.accepted = 1 THEN 1 ELSE 0 END) AS accepted
                   FROM scenes s LEFT JOIN labels l
                   ON l.scene_token = s.scene_token AND l.scenario_id = s.scenario_id
                   GROUP BY s.scenario_id"""
            ).fetchall()
        return [dict(r) for r in rows]
