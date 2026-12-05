"""Precision of the verifier against a hand-labeled file.

labels CSV columns: scene_token, scenario_id, is_true (0/1). Precision is computed only over
scenes the verifier marked as a match, so it reflects what a reviewer would actually see.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass


@dataclass
class PrecisionReport:
    stage: str
    flagged: int
    true_positives: int
    precision: float | None
    labeled_total: int


def precision(predictions: dict[str, bool], gold: dict[str, bool], stage: str) -> PrecisionReport:
    common = [k for k in gold if k in predictions]
    flagged = [k for k in common if predictions[k]]
    tp = sum(1 for k in flagged if gold[k])
    return PrecisionReport(
        stage=stage,
        flagged=len(flagged),
        true_positives=tp,
        precision=(tp / len(flagged)) if flagged else None,
        labeled_total=len(common),
    )


def load_gold(path: str) -> dict[str, bool]:
    with open(path, newline="") as f:
        return {r["scene_token"]: r["is_true"].strip() == "1" for r in csv.DictReader(f)}
