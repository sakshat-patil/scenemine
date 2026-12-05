"""FastAPI backend for the triage tool."""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from scenemine.ranker import TriageRanker
from scenemine.store import Store

STATIC = Path(__file__).resolve().parent.parent / "web" / "dist"


class LabelIn(BaseModel):
    scene_token: str
    scenario_id: str
    accepted: bool


def create_app(db_path: str | None = None) -> FastAPI:
    store = Store(db_path or os.environ.get("SCENEMINE_DB", "data/scenemine.sqlite"))
    app = FastAPI(title="SceneMine triage")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    state: dict = {"ranker": TriageRanker()}

    @app.get("/api/stats")
    def stats():
        return store.stats()

    @app.get("/api/queue/{scenario_id}")
    def queue(scenario_id: str, limit: int = 50):
        """Unlabeled candidates, ranked by the current model (cold start: mining score)."""
        rows = store.unlabeled(scenario_id, limit=10_000)
        ranker: TriageRanker = state["ranker"]
        scores = ranker.score(rows)
        ordered = sorted(zip(scores, rows), key=lambda t: -t[0])[:limit]
        return [{**r, "rank_score": float(s)} for s, r in ordered]

    @app.post("/api/labels")
    def label(body: LabelIn):
        store.label(body.scene_token, body.scenario_id, body.accepted)
        return {"ok": True}

    @app.post("/api/retrain/{scenario_id}")
    def retrain(scenario_id: str):
        labeled = store.labeled(scenario_id)
        labels = [int(r["accepted"]) for r in labeled]
        try:
            state["ranker"] = TriageRanker().fit(labeled, labels)
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e))
        return {"n_labels": len(labels), "weights": state["ranker"].weights()}

    if STATIC.exists():
        @app.get("/")
        def index():
            return FileResponse(STATIC / "index.html")

        app.mount("/", StaticFiles(directory=STATIC), name="static")
    return app

