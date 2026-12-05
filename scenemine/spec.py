"""Scenario specs: a small YAML schema compiled to Spark SQL predicates.

A spec is a set of structured conditions that a candidate scene must satisfy at the
annotation / CAN-bus level, plus a natural-language description that the VLM verifies later.

    id: jaywalker_unprotected_left
    description: A pedestrian crosses mid-block while the ego vehicle turns left without a protected phase.
    require:
      actor_category: human.pedestrian
      min_actor_speed_mps: 0.5
      ego_maneuver: left_turn
      ego_speed_mps: [0, 12]
    min_actors: 1
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Columns the mining job reads. Keep in sync with mining.build_candidates.
ALLOWED_FIELDS = {
    "actor_category": "STRING",
    "actor_speed_mps": "DOUBLE",
    "ego_speed_mps": "DOUBLE",
    "ego_yaw_rate": "DOUBLE",
    "ego_maneuver": "STRING",
    "distance_m": "DOUBLE",
}

_RANGE_SUFFIX = {"min_": ">=", "max_": "<="}


@dataclass(frozen=True)
class ScenarioSpec:
    id: str
    description: str
    require: dict = field(default_factory=dict)
    min_actors: int = 1

    @staticmethod
    def from_dict(d: dict) -> "ScenarioSpec":
        if "id" not in d or "description" not in d:
            raise ValueError("spec needs 'id' and 'description'")
        spec = ScenarioSpec(
            id=str(d["id"]),
            description=str(d["description"]).strip(),
            require=dict(d.get("require") or {}),
            min_actors=int(d.get("min_actors", 1)),
        )
        spec.predicates()  # validate eagerly
        return spec

    def predicates(self) -> list[str]:
        """Compile `require` into Spark SQL boolean expressions over the actor-level table."""
        out: list[str] = []
        for key, value in self.require.items():
            out.append(_compile_one(key, value))
        return out

    def where_clause(self) -> str:
        preds = self.predicates()
        return " AND ".join(f"({p})" for p in preds) if preds else "TRUE"


def load_specs(path: str | Path) -> list[ScenarioSpec]:
    data = yaml.safe_load(Path(path).read_text())
    items = data["scenarios"] if isinstance(data, dict) and "scenarios" in data else data
    return [ScenarioSpec.from_dict(x) for x in items]


def _compile_one(key: str, value) -> str:
    # Range form: min_<field> / max_<field>
    for prefix, op in _RANGE_SUFFIX.items():
        if key.startswith(prefix):
            col = key[len(prefix):]
            _check_field(col, numeric=True)
            return f"{col} {op} {float(value)!r}"
    # Range as a two-element list: field: [lo, hi]
    if isinstance(value, list) and len(value) == 2:
        _check_field(key, numeric=True)
        lo, hi = (float(v) for v in value)
        return f"{key} BETWEEN {lo!r} AND {hi!r}"
    if isinstance(value, bool):
        raise ValueError(f"boolean value not supported for '{key}'")
    if isinstance(value, (int, float)):
        _check_field(key, numeric=True)
        return f"{key} = {float(value)!r}"
    _check_field(key, numeric=False)
    return f"{key} = '{_escape(str(value))}'"


def _check_field(col: str, numeric: bool) -> None:
    if col not in ALLOWED_FIELDS:
        raise ValueError(f"unknown field '{col}'; allowed: {sorted(ALLOWED_FIELDS)}")
    is_num = ALLOWED_FIELDS[col] == "DOUBLE"
    if numeric != is_num:
        raise ValueError(f"field '{col}' is {'numeric' if is_num else 'string'}")


def _escape(s: str) -> str:
    if not s.replace("_", "").replace(".", "").isalnum():
        raise ValueError(f"unsafe string literal: {s!r}")
    return s
