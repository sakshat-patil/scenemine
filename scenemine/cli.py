"""Command line: mine -> verify -> serve."""
from __future__ import annotations

import argparse
import json

from scenemine.spec import load_specs


def cmd_validate(args) -> int:
    specs = load_specs(args.specs)
    for s in specs:
        print(f"{s.id}: WHERE {s.where_clause()}")
    return 0


def cmd_mine(args) -> int:
    from scenemine.mining import run_mining

    specs = load_specs(args.specs)
    n = run_mining(args.annotations, args.canbus, specs, args.out)
    print(f"mined {n} candidate rows -> {args.out}")
    return 0


def cmd_ingest_real(args) -> int:
    from scenemine.real_data import write_real_parquet

    ann, can = write_real_parquet(args.dataroot, args.annotations, args.canbus, args.version, args.can_message)
    print(f"ingested {ann} annotation rows and {can} CAN rows")
    return 0


def cmd_import(args) -> int:
    """Load mined candidates (parquet) into the triage store, optionally with CLIP/VLM verdicts."""
    import pandas as pd

    from scenemine.store import Store

    df = pd.read_parquet(args.candidates)
    verdicts = {}
    if args.verdicts:
        with open(args.verdicts) as f:
            verdicts = json.load(f)  # {scene_token: {"clip_score":..,"vlm_match":..,"vlm_reason":..}}
    rows = []
    for r in df.to_dict(orient="records"):
        v = verdicts.get(r["scene_token"], {})
        rows.append({
            "scene_token": r["scene_token"],
            "scenario_id": r["scenario_id"],
            "drive_id": r.get("drive_id"),
            "n_samples": int(r.get("n_samples") or 0),
            "n_actor_types": int(r.get("n_actor_types") or 0),
            "ego_speed_mps": r.get("ego_speed_mps"),
            "ego_yaw_rate": r.get("ego_yaw_rate"),
            "clip_score": v.get("clip_score"),
            "vlm_match": None if v.get("vlm_match") is None else int(bool(v["vlm_match"])),
            "vlm_reason": v.get("vlm_reason"),
            "frame_path": v.get("frame_path"),
        })
    Store(args.db).upsert_scenes(rows)
    print(f"imported {len(rows)} candidates into {args.db}")
    return 0


def cmd_serve(args) -> int:
    import os

    import uvicorn

    os.environ["SCENEMINE_DB"] = args.db
    uvicorn.run("scenemine.api:create_app", factory=True, host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="scenemine")
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="compile specs to SQL and print them")
    v.add_argument("specs")
    v.set_defaults(fn=cmd_validate)

    m = sub.add_parser("mine", help="Spark: annotations + CAN-bus -> candidates")
    m.add_argument("--specs", required=True)
    m.add_argument("--annotations", required=True)
    m.add_argument("--canbus", required=True)
    m.add_argument("--out", required=True)
    m.set_defaults(fn=cmd_mine)

    r = sub.add_parser("ingest-real", help="official nuScenes + CAN-bus JSON -> canonical parquet")
    r.add_argument("--dataroot", required=True)
    r.add_argument("--version", default="v1.0-trainval")
    r.add_argument("--can-message", default="pose")
    r.add_argument("--annotations", required=True)
    r.add_argument("--canbus", required=True)
    r.set_defaults(fn=cmd_ingest_real)

    i = sub.add_parser("import", help="candidates -> triage store")
    i.add_argument("--candidates", required=True)
    i.add_argument("--verdicts", help="optional JSON of CLIP/VLM verdicts per scene")
    i.add_argument("--db", default="data/scenemine.sqlite")
    i.set_defaults(fn=cmd_import)

    s = sub.add_parser("serve", help="run the triage API")
    s.add_argument("--db", default="data/scenemine.sqlite")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    s.set_defaults(fn=cmd_serve)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
