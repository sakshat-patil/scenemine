"""Ranking model trained on accept/reject labels from the triage tool.

Features are cheap, per-candidate numbers from mining (sample counts, actor types, CAN-bus
speed/yaw) plus the CLIP score when available. Logistic regression is deliberate: with a few
hundred labels it is more stable than gradient boosting and its weights are inspectable.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

FEATURES = ["n_samples", "n_actor_types", "ego_speed_mps", "abs_yaw_rate", "clip_score"]


def featurize(rows: list[dict]) -> np.ndarray:
    X = []
    for r in rows:
        X.append([
            float(r.get("n_samples") or 0),
            float(r.get("n_actor_types") or 0),
            float(r.get("ego_speed_mps") or 0),
            abs(float(r.get("ego_yaw_rate") or 0)),
            float(r.get("clip_score") or 0),
        ])
    return np.asarray(X, dtype=float)


class TriageRanker:
    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.model: LogisticRegression | None = None

    def fit(self, rows: list[dict], labels: list[int]) -> "TriageRanker":
        if len(set(labels)) < 2:
            raise ValueError("need both accept (1) and reject (0) labels to fit")
        X = self.scaler.fit_transform(featurize(rows))
        self.model = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X, labels)
        return self

    def score(self, rows: list[dict]) -> np.ndarray:
        if self.model is None:  # cold start: fall back to mining score
            return np.array([float(r.get("n_samples") or 0) for r in rows])
        return self.model.predict_proba(self.scaler.transform(featurize(rows)))[:, 1]

    def weights(self) -> dict[str, float]:
        if self.model is None:
            return {}
        return dict(zip(FEATURES, map(float, self.model.coef_[0])))
